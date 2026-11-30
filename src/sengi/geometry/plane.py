"""Filtered host geometry for planes through packed float32 vertices."""
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def cross_component(a: Sequence[int], b: Sequence[int], axis: int) -> int:
    """Return one exact component of the cross product of integer triples."""
    u, v = (axis + 1) % 3, (axis + 2) % 3
    return a[u] * b[v] - a[v] * b[u]


def dyadic_corners(face: NDArray[np.float64]) -> list[list[int]]:
    """Encode packed float32 corners as integer multiples of 2**-149."""
    return [[int(float(x) * 2**149) for x in corner] for corner in face]


def subtract_dyadic(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Subtract two dyadic vectors in the same integer units."""
    return [x - y for x, y in zip(a, b, strict=True)]


def cross_error(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Bound component rounding error, including the two edge differences."""
    errors = np.empty_like(a)
    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        errors[..., axis] = 2.0**-48 * (
            np.abs(a[..., j] * b[..., k]) + np.abs(a[..., k] * b[..., j])
        )
    return errors


def _exact_difference(
    a: NDArray[np.float64], b: NDArray[np.float64], difference: NDArray[np.float64],
) -> NDArray[np.bool_]:
    virtual_b = a - difference
    return (a - (difference + virtual_b)) + (virtual_b - b) == 0.


def _split(value: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    expanded = (2.**27 + 1.) * value
    high = expanded - (expanded - value)
    return high, value - high


def _exact_product(
    a: NDArray[np.float64], b: NDArray[np.float64], product: NDArray[np.float64],
) -> NDArray[np.bool_]:
    # Dekker's product residual. Float32 coordinate differences and their
    # products are far from the binary64 underflow and overflow limits.
    ah, al = _split(a)
    bh, bl = _split(b)
    return al * bl - (((product - ah * bh) - al * bh) - ah * bl) == 0.


def facet_normals(facets: NDArray[np.float32]) -> NDArray[np.float64]:
    """Return widened, consistently oriented twice-area vectors for triangles."""
    a, b, c = facets.T.astype(np.float64, order="C").transpose(1, 0, 2)
    u, v = b - a, c - b
    normals = np.empty((len(facets), 3), dtype=np.float64)
    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        uv, vu = u[j] * v[k], u[k] * v[j]
        normal = uv - vu
        normals[:, axis] = normal
        # Compare 2**-48 times the permanent with 2**-40 times the estimate.
        ids = np.flatnonzero(np.abs(uv) + np.abs(vu) > 2.**8 * np.abs(normal))
        if not len(ids):
            continue
        uj, uk, vj, vk = u[j, ids], u[k, ids], v[j, ids], v[k, ids]
        exact = (
            _exact_difference(b[j, ids], a[j, ids], uj)
            & _exact_difference(b[k, ids], a[k, ids], uk)
            & _exact_difference(c[j, ids], b[j, ids], vj)
            & _exact_difference(c[k, ids], b[k, ids], vk)
            & _exact_product(uj, vk, uv[ids])
            & _exact_product(uk, vj, vu[ids])
        )
        for i in ids[~exact]:
            x, y, z = dyadic_corners(facets[i].astype(np.float64))
            ab, bc = subtract_dyadic(y, x), subtract_dyadic(z, y)
            normals[i, axis] = float(cross_component(ab, bc, axis)) * 2.0**-298
    return normals
