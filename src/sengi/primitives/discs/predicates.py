"""Filtered predicates for polynomials in the packed float32 disc inputs."""
from typing import TYPE_CHECKING

import warp as wp

from sengi.warp.contracts import WarpRef, warp_func


# Warp performs double arithmetic and vector indexing in device code. Its
# Python scalar and vector stubs do not describe those operators.
if TYPE_CHECKING:
    _Double = float
    _Float = float

    def _constant(value: float) -> float: ...

    class _Pair:
        def __init__(self, first: float, second: float) -> None: ...
        def __getitem__(self, index: int) -> float: ...

    class _Terms:
        def __getitem__(self, index: int) -> float: ...

    class _Point:
        def __getitem__(self, index: int) -> float: ...

    class _Expansion:
        def __getitem__(self, index: int) -> float: ...
        def __setitem__(self, index: int, value: float) -> None: ...

    class _PointTerms:
        def __init__(self, *terms: float) -> None: ...
        def __getitem__(self, index: int) -> float: ...
else:
    _Double = wp.float64
    _Float = wp.float32
    _constant = wp.constant
    _Pair = wp.vec2d
    _Terms = wp.vec4d
    _Point = wp.vec2
    # A square of n terms has n(n+1)/2 partial products, each adding
    # at most four expansion terms. The discriminant uses (1, 1, 4)
    # terms and can grow 48 times. The endpoint uses (3, 3, 1), whose
    # general bound is 52. Its two float32 coordinates and one product
    # per offset tighten the actual bound to 23, including the radius.
    _Expansion = wp.types.vector(52, wp.float64)
    _PointTerms = wp.types.vector(7, wp.float64)

MAGNITUDE_FILTER = _constant(_Double(2.0 ** -20))
SIGN_FILTER = _constant(_Double(32.0 * 2.0 ** -53))
_POW2_NEG_224 = _constant(_Double(2.0 ** -224))
_POW2_NEG_112 = _constant(_Double(2.0 ** -112))
_POW2_112 = _constant(_Double(2.0 ** 112))
_POW2_224 = _constant(_Double(2.0 ** 224))


@warp_func
def _two_sum(a: _Double, b: _Double) -> _Pair:
    total = a + b
    b_rounded = total - a
    error = (a - (total - b_rounded)) + (b - b_rounded)
    return _Pair(total, error)


@warp_func
def _split_product_operand(x: _Double) -> _Pair:
    # Move the operand into the normal float32 range before splitting.
    # The widest input has 49 bits (the 25-bit overflow midpoint times
    # a float32 direction). Rounding to 24 bits leaves a residual at
    # most half the spacing, with at most 24 bits or an exact power of two.
    magnitude = wp.abs(x)
    scale = _Double(1.0)
    inverse = _Double(1.0)
    if magnitude < _POW2_NEG_224:
        scale = _POW2_224
        inverse = _POW2_NEG_224
    elif magnitude < _POW2_NEG_112:
        scale = _POW2_112
        inverse = _POW2_NEG_112
    elif magnitude > _POW2_224:
        scale = _POW2_NEG_224
        inverse = _POW2_224
    elif magnitude > _POW2_112:
        scale = _POW2_NEG_112
        inverse = _POW2_112
    high = _Double(_Float(x * scale)) * inverse
    return _Pair(high, x - high)


@warp_func
def _component(value: WarpRef[_Double]) -> _Double:
    # Take the component by reference so Warp loads only the indexed scalar.
    return value


@warp_func
def _grow(expansion: WarpRef[_Expansion], length: int, value: _Double) -> int:
    # Grow a nonoverlapping expansion in order of increasing magnitude.
    # The last nonzero component gives the exact sign.
    if value == _Double(0.0):
        return length
    carry = value
    write = int(0)
    for read in range(length):
        parts = _two_sum(carry, _component(expansion[read]))
        if parts[1] != _Double(0.0):
            expansion[write] = parts[1]
            write += 1
        carry = parts[0]
    if carry != _Double(0.0):
        expansion[write] = carry
        write += 1
    return write


@warp_func(inline=False)
def _add_product(expansion: WarpRef[_Expansion], length: int, a: _Double, b: _Double) -> int:
    if a == _Double(0.0) or b == _Double(0.0):
        return length
    x = _split_product_operand(a)
    y = _split_product_operand(b)
    # A zero low part removes one row or column of the exact product.
    i = int(x[1] == _Double(0.0))
    y_start = int(y[1] == _Double(0.0))
    while i < 2:
        for j in range(y_start, 2):
            length = _grow(expansion, length, x[1 - i] * y[1 - j])
        i += 1
    return length


@warp_func
def _add_square(expansion: WarpRef[_Expansion], length: int, terms: _Terms, sign: _Double) -> int:
    count = int(4)
    while count > 0:
        if terms[count - 1] != _Double(0.0):
            break
        count -= 1
    for i in range(count):
        a = sign * terms[i]
        length = _add_product(expansion, length, a, terms[i])
        for j in range(i):
            # Apply the exact factor of two to the whole partial product.
            # Scaling a binary32 product by two preserves its significand.
            length = _add_product(expansion, length, _Double(2.0) * a, terms[j])
    return length


@warp_func
def _sum(terms: _Terms) -> _Double:
    return (terms[0] + terms[1]) + (terms[2] + terms[3])


@warp_func
def _absolute_sum(terms: _Terms) -> _Double:
    return (wp.abs(terms[0]) + wp.abs(terms[1])) + (wp.abs(terms[2]) + wp.abs(terms[3]))


@warp_func
def _estimate(expansion: WarpRef[_Expansion], length: int) -> _Double:
    # Grow-Expansion preserves nonadjacency under round-to-nearest-even.
    # The sum of all lower magnitudes is below half the top magnitude,
    # so summing from smallest has relative error below 3 * gamma_51.
    total = _Double(0.0)
    for i in range(length):
        total += _component(expansion[i])
    return total


@warp_func(inline=False)
def exact_point_difference(query: _Point, center: _Point, radius: _Float) -> _Double:
    """Refine (q-c)²-r² for binary32 coordinates and radius."""
    # All seven products are exact in binary64. Expanding each offset
    # before multiplication retains small coordinates lost in q-c.
    qx, qy = _Double(query[0]), _Double(query[1])
    cx, cy = _Double(center[0]), _Double(center[1])
    r = _Double(radius)
    terms = _PointTerms(qx * qx, cx * cx, _Double(-2.0) * qx * cx,
                        qy * qy, cy * cy, _Double(-2.0) * qy * cy, -r * r)
    expansion = _Expansion()
    length = int(0)
    i = int(0)
    while i < 7:
        length = _grow(expansion, length, _component(terms[i]))
        i += 1
    return _estimate(expansion, length)


# Keep the expansion's dynamically indexed local storage out of the fast
# query code. Only ambiguous or strongly cancelled results reach this call.
@warp_func(inline=False)
def _exact_quadratic_difference(x: _Terms, y: _Terms, z: _Terms) -> _Double:
    expansion = _Expansion()
    length = _add_square(expansion, 0, x, _Double(1.0))
    length = _add_square(expansion, length, y, _Double(1.0))
    length = _add_square(expansion, length, z, _Double(-1.0))
    return _estimate(expansion, length)


@warp_func
def quadratic_difference(x: _Terms, y: _Terms, z: _Terms,
                         filter_scale: _Double) -> _Double:
    """Evaluate sum(x)^2 + sum(y)^2 - sum(z)^2 with an exact sign.

    Inputs are widened float32 values or exact products of a float32 value
    with another float32 value or the 25-bit float32 overflow midpoint.
    The three squares must contribute at most 52 expansion terms before
    zero elimination.
    """
    sx, sy, sz = _sum(x), _sum(y), _sum(z)
    value = sx * sx + sy * sy - sz * sz
    ax, ay, az = _absolute_sum(x), _absolute_sum(y), _absolute_sum(z)
    # The two levels of summation, their squares and the final two adds
    # introduce at most seven roundings on any term. Allow for rounding of
    # the absolute bound itself with 32 unit roundoffs for sign decisions.
    magnitude = ax * ax + ay * ay + az * az
    if wp.abs(value) > filter_scale * magnitude or magnitude == _Double(0.0):
        return value
    return _exact_quadratic_difference(x, y, z)


@warp_func(inline=False)
def _exact_linear_dot(x: _Terms, y: _Terms, dx: _Double, dy: _Double) -> _Double:
    expansion = _Expansion()
    length = int(0)
    for i in range(4):
        length = _add_product(expansion, length, dx, x[i])
        length = _add_product(expansion, length, dy, y[i])
    return _estimate(expansion, length)


@warp_func
def linear_dot(x: _Terms, y: _Terms, dx: _Double, dy: _Double,
               filter_scale: _Double) -> _Double:
    """Evaluate dx * sum(x) + dy * sum(y), preserving its exact sign."""
    value = dx * _sum(x) + dy * _sum(y)
    magnitude = wp.abs(dx) * _absolute_sum(x) + wp.abs(dy) * _absolute_sum(y)
    if wp.abs(value) > filter_scale * magnitude or magnitude == _Double(0.0):
        return value

    return _exact_linear_dot(x, y, dx, dy)
