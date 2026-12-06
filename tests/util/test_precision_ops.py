"""Exact rational oracles for the native binary32 arithmetic."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest
import warp as wp

from benchmarks.ops_kernels import OPERATIONS, operation_kernel
from sengi.util.precision import FP32

U = Fraction(1, 2**24)
OPS = {op.name: op for op in OPERATIONS}


@pytest.fixture(scope="module")
def cuda():
    if not wp.is_cuda_available():
        pytest.skip("native precision operations require CUDA")
    return wp.get_device("cuda:0")


def run_gpu(cuda, expression, inputs, count=32, *, fast_math=True):
    inputs = wp.array(np.ascontiguousarray(inputs, dtype=np.float32), device=cuda)
    output = wp.empty((inputs.shape[0], 6), dtype=wp.float32, device=cuda)
    kernel = operation_kernel(expression, fast_math=fast_math)
    wp.launch(kernel, inputs.shape[0], inputs=[inputs, count], outputs=[output],
              device=cuda, block_dim=128)
    return output.numpy()


def test_precision_headers_in_dual_device_module_on_cpu():
    @wp.func_native("""
        const auto square = bvh::Cfp32::mul(bvh::Cfp32::from_float(x), x);
        return bvh::round_value<bvh::Round::nearest>(bvh::Cfp32::sqrt(square))
             + bvh::Fp32::add(x, 0.0f);
    """)
    def twice(x: float) -> float: ...

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(values: wp.array(dtype=float)):
        values[wp.tid()] = twice(values[wp.tid()])

    wp.set_module_options({"extra_build_options": FP32.native.to_build_options()}, module=kernel.module)
    values = wp.array([1.5], dtype=float, device="cpu")
    wp.launch(kernel, 1, inputs=[values], device="cpu")
    np.testing.assert_array_equal(values.numpy(), [3.0])


def fraction(value):
    return Fraction(float(value))


def power2(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def binary32(value, mode="nearest"):
    """Round the rational directly to bits, without a binary64 midpoint."""
    if value == 0:
        return 0
    if value < 0:
        reverse = {"nearest": "nearest", "down": "up", "up": "down"}
        return 0x80000000 | binary32(-value, reverse[mode])
    e = value.numerator.bit_length() - value.denominator.bit_length()
    if value < power2(e):
        e -= 1
    lattice = max(-149, e - 23)
    scaled = value / power2(lattice)
    word, remainder = divmod(scaled.numerator, scaled.denominator)
    if mode == "up":
        word += remainder != 0
    elif mode == "nearest":
        twice = 2 * remainder
        word += twice > scaled.denominator or (twice == scaled.denominator and word % 2 == 1)
    if word == 1 << 24:
        lattice += 1
        word >>= 1
    if lattice > 104:
        return 0x7f7fffff if mode == "down" else 0x7f800000
    if word < 1 << 23:
        return word
    return ((lattice + 150) << 23) | (word & 0x007fffff)


def check_pair(words):
    hi, lo = map(fraction, words)
    value = hi + lo
    assert binary32(value) & 0x7fffffff == int(words[0].view(np.uint32)) & 0x7fffffff
    if value != 0:
        assert (hi > 0) == (value > 0)
    return value


def bit_samples(rng, shape, low=-16, high=16):
    mantissa = rng.integers(0, 1 << 23, shape, dtype=np.uint32)
    exponent = rng.integers(low + 127, high + 128, shape, dtype=np.uint32) << 23
    sign = rng.integers(0, 2, shape, dtype=np.uint32) << 31
    return (sign | exponent | mantissa).view(np.float32)


@pytest.mark.parametrize("name", ["two_sum", "fast_two_sum", "two_diff", "two_prod"])
def test_error_free_transforms(cuda, name):
    rng = np.random.default_rng(42)
    binary = bit_samples(rng, (4096, 2), -24, 21)
    # Exhaust all pairs of six low significand bits in two selected binades.
    bits = np.stack(np.meshgrid(np.arange(64, dtype=np.uint32) + 0x3f800000,
                                np.arange(64, dtype=np.uint32) + 0xbf000000), -1)
    sweep = bits.reshape(-1, 2).view(np.float32)
    shifts = (-37, 61) if name == "two_prod" else (-101, 125)
    edge = [np.ldexp(sweep[::5], shift) for shift in shifts]
    rows = np.vstack((binary, sweep, *edge, [[0.0, -0.0], [1.0, 2**-24], [1.0, -1.0]])).astype(np.float32)
    if name == "fast_two_sum":
        rows[np.abs(rows[:, 0]) < np.abs(rows[:, 1])] = rows[
            np.abs(rows[:, 0]) < np.abs(rows[:, 1]), ::-1
        ]
    result = run_gpu(cuda, OPS[name].fp32, rows)
    for (a, b), words in zip(rows, result[:, :2], strict=True):
        x, y = fraction(a), fraction(b)
        expected = x*y if name == "two_prod" else x-y if name == "two_diff" else x+y
        assert check_pair(words) == expected
        assert int(words[0].view(np.uint32)) & 0x7fffffff == binary32(expected) & 0x7fffffff


def pair_inputs():
    rng = np.random.default_rng(123)
    heads = bit_samples(rng, (1024, 2), -12, 12)
    tails = np.spacing(abs(heads)) * rng.uniform(-0.49, 0.49, heads.shape).astype(np.float32)
    vals = np.stack((heads, tails), -1).reshape(-1, 4)
    critical = np.array([
        [1.0, 2**-24, 1.0, -2**-25],
        [1.0, -2**-25, -1.0, 2**-25],
        [1.0, 2**-24, -1.0, -2**-25],
        [2.0, -2**-24, 2.0, 2**-23],
        [0.0, -0.0, -1.0, 0.0],
        [8.0, 0.0, 2.0, 0.0],
        [2**48, 2**20, 2**-47, -2**-75],
    ], dtype=np.float32)
    return np.vstack((vals, critical))


@pytest.mark.parametrize("name", [
    "from_float", "normalize", "sign", "compare_float", "compare_pair",
    "add_float", "add_pair", "sub_pair", "mul_float", "mul_pair", "div_float", "div_pair",
    "round_nearest", "round_down", "round_up", "lower_enclosure", "upper_enclosure",
    "relative_error_enclosure",
])
def test_double_word_operations(cuda, name):
    bound = {"add_float": 2*U**2, "add_pair": 3*U**2+13*U**3,
             "sub_pair": 3*U**2+13*U**3, "mul_float": 2*U**2, "mul_pair": 5*U**2,
             "div_float": 3*U**2, "div_pair": 14*U**2}
    rows = pair_inputs()
    if name.endswith("_enclosure"):
        rows[:, 2] = abs(rows[:, 2])
    if name == "relative_error_enclosure":
        rows[:, 2] = np.minimum(rows[:, 2], np.float32(2**-10))
    if name == "normalize":
        rows[:, 1] = rows[::-1, 0]
    result = run_gpu(cuda, OPS[name].cfp32, rows)
    for raw, words in zip(rows, result[:, :2], strict=True):
        a, t, b, q = map(fraction, raw)
        x, y = a+t, b+q
        if name == "from_float":
            assert check_pair(words) == a
        elif name == "normalize":
            assert check_pair(words) == x
        elif name == "sign" or name.startswith("compare"):
            difference = x if name == "sign" else x-b if name == "compare_float" else x-y
            assert words[0] == (difference > 0) - (difference < 0)
        elif name.startswith("round_"):
            assert int(words[0].view(np.uint32)) & 0x7fffffff == binary32(x, name[6:]) & 0x7fffffff
            if words[0]:
                assert (words[0] > 0) == (x > 0)
        elif name == "lower_enclosure":
            assert fraction(words[0]) <= x-b
        elif name == "upper_enclosure":
            assert fraction(words[0]) >= x+b
        elif name == "relative_error_enclosure":
            assert fraction(words[0]) >= b*abs(x)/(1-b)
        else:
            rhs = b if name.endswith("_float") else y
            operation = name.split("_")[0]
            if operation == "add":
                expected = x+rhs
            elif operation == "sub":
                expected = x-rhs
            elif operation == "mul":
                expected = x*rhs
            else:
                expected = x/rhs
            assert abs(check_pair(words) - expected) <= bound[name]*abs(expected)


@pytest.mark.parametrize("fast_math", [True, False], ids=["normal", "subnormal-residuals"])
def test_double_word_sqrt(cuda, fast_math):
    if fast_math:
        rows = pair_inputs()
        rows[:, :2] *= np.where(rows[:, :1] < 0, -1, 1)
    else:
        # CUDA fast math may flush the subnormal tail and residual.
        rows = np.array([[2**-102, 0, 1, 0], [2**-101, 2**-128, 1, 0]], dtype=np.float32)
    result = run_gpu(cuda, OPS["sqrt"].cfp32, rows, fast_math=fast_math)
    radius = Fraction(25, 8)*U**2
    for (a, t, _, _), words in zip(rows, result[:, :2], strict=True):
        x = fraction(a) + fraction(t)
        value = check_pair(words)
        assert (1-radius)**2*x <= value**2 <= (1+radius)**2*x


def test_pair_multiplication_omits_low_word_product(cuda):
    tail = 3 * 2**-26
    rows = np.array([[1.25, tail, 1.25, -tail]], dtype=np.float32)
    result = run_gpu(cuda, OPS["mul_pair"].cfp32, rows)
    # The cross terms cancel. Algorithm 11 omits the remaining low product.
    np.testing.assert_array_equal(result[0, :2], [1.5625, 0.0])


@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("policy", ["Fp32", "Cfp32"])
def test_relative_enclosure_with_normal_error_and_subnormal_numerator(cuda, fast_math, policy):
    rows = np.array([[0x00800000, 0, 0x3f000000], [0x80800000, 0, 0x3f000000]],
                    dtype=np.uint32).view(np.float32)
    x = "v[0]" if policy == "Fp32" else "bvh::FloatPair{v[0], v[1]}"
    expression = (
        f"[&]() {{ const auto x = {x}; "
        "const float error = bvh::relative_error_enclosure(x, v[2]); "
        "return bvh::PrecisionVec3<float>{error, bvh::lower_enclosure(x, error), "
        "bvh::upper_enclosure(x, error)}; }()"
    )
    result = run_gpu(cuda, expression, rows, fast_math=fast_math)
    assert np.all(result[:, 0].view(np.uint32) == 0x00800000)
    exact = np.array([0x01000000, 0x81000000], dtype=np.uint32).view(np.float32)
    assert np.all(result[:, 2] <= exact)
    assert np.all(exact <= result[:, 4])


def monomials(name, values, n):
    if name.startswith("sum_"):
        return [values[:n]]
    a, b = values[:n], values[n:2*n]
    if name == "diff_of_products":
        return [[a[0]*a[1], -b[0]*b[1]]]
    if name.startswith("dot"):
        return [[x*y for x, y in zip(a, b, strict=True)]]
    if name.startswith("squared"):
        vector = a if name.startswith("squared_length") else [x-y for x, y in zip(a, b, strict=True)]
        return [[x*x for x in vector]]
    c = values[2*n:3*n]
    if name.startswith("orient"):
        p = a
        a = [x-y for x, y in zip(b, p, strict=True)]
        b = [x-y for x, y in zip(c, p, strict=True)]
        c = [x-y for x, y in zip(values[3*n:4*n], p)] if n == 3 else []
    if n == 2:
        return [[a[0]*b[1], -a[1]*b[0]]]
    cross = [[a[i]*b[j], -a[j]*b[i]] for i, j in ((1, 2), (2, 0), (0, 1))]
    if name == "cross3":
        return cross
    return [[x*z for pair, z in zip(cross, c, strict=True) for x in pair]]


def gamma(depth):
    return depth*U/(1-depth*U)


@pytest.mark.parametrize("name,n,k,cf", [
    ("diff_of_products", 2, 2, 5), ("dot2", 2, 2, 5), ("dot3", 3, 3, 10),
    ("cross2", 2, 2, 5), ("cross3", 3, 2, 5), ("det3", 3, 5, 16),
    ("orient2d", 2, 4, 9), ("orient3d", 3, 8, 21),
    ("squared_length2", 2, 2, 5), ("squared_length3", 3, 3, 10),
    ("squared_distance2", 2, 4, 13), ("squared_distance3", 3, 5, 20),
    *[(f"sum_{n}", n, max(n-1, 0), None) for n in (0, 1, 2, 3, 8, 32)],
    ("sum_count", 8, 7, None),
])
@pytest.mark.parametrize("policy", ["Fp32", "Cfp32"])
def test_vector_bounds(cuda, name, n, k, cf, policy):
    rng = np.random.default_rng(19)
    rows = bit_samples(rng, (512, 32), -11, 11)
    related = rng.uniform(-4, 4, (64, 32)).astype(np.float32)
    if name.startswith("sum"):
        related[:, 0] = 2**24
        related[:, 1] = -2**24
        related[:, 2] = 1.0
        related[:6, :3] = list(permutations((2**24, -2**24, 1)))
    else:
        related[:, n:2*n] = np.nextafter(related[:, :n], np.float32(np.inf))
    rows = np.vstack((rows, related))
    expression = OPS[name].expression(policy)
    outputs = run_gpu(cuda, expression, rows, n)
    bound = gamma(k) if policy == "Fp32" else (
        gamma(max(n-2, 0))*gamma(k) if cf is None else cf*U**2
    )
    for row, output in zip(rows, outputs, strict=True):
        terms = monomials(name, list(map(fraction, row)), n)
        for i, component in enumerate(terms):
            value = check_pair(output[2*i:2*i+2])
            assert abs(value - sum(component)) <= bound*sum(map(abs, component))


@pytest.mark.parametrize("policy", ["Fp32", "Cfp32"])
def test_reversal_and_closed_caps(cuda, policy):
    if policy == "Cfp32":
        rows = bit_samples(np.random.default_rng(248), (512, 6), -4, 4)
        cross = run_gpu(cuda, OPS["cross3"].expression(policy), rows)
        reversed_cross = run_gpu(cuda, OPS["cross3"].expression(policy), np.roll(rows, 3, axis=1))
        np.testing.assert_array_equal(cross, -reversed_cross)

    points = [[0, 0, 3, 4], [0, 0, 4, 3], [0, 0, -3, -4]]
    cap = np.float32(25)
    for direction in ("nearest", "down", "up"):
        expression = f"bvh::round_value<bvh::Round::{direction}>({OPS['squared_distance2'].expression(policy)})"
        result = run_gpu(cuda, expression, points)[:, 0]
        np.testing.assert_array_equal(result, cap)
        assert np.all(result <= cap)
        assert np.all(result > np.nextafter(cap, np.float32(0)))
        assert np.all(result < np.nextafter(cap, np.float32(np.inf)))


@pytest.mark.parametrize("name", ["two_prod", "add_pair", "div_pair", "sqrt", "orient3d", "round_up"])
def test_normal_arithmetic_is_identical_under_fast_math(cuda, name):
    rows = pair_inputs()[:128].copy()
    if name == "sqrt":
        rows[:, :2] *= np.where(rows[:, :1] < 0, -1, 1)
    if name == "orient3d":
        rows = bit_samples(np.random.default_rng(59), (128, 12), -9, 9)
    expr = OPS[name].cfp32
    precise = operation_kernel(expr, fast_math=False)
    fast = operation_kernel(expr, fast_math=True)
    assert wp.get_module_options(precise.module)["fast_math"] is False
    assert wp.get_module_options(fast.module)["fast_math"] is True
    expected = run_gpu(cuda, expr, rows, fast_math=False)
    np.testing.assert_array_equal(run_gpu(cuda, expr, rows, fast_math=True), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_directed_arithmetic_preserves_infinite_inputs(device):
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")

    @wp.func_native("""
        return wp::vec4(bvh::sqrt_down(x), bvh::add_down(x, 1.f),
                        bvh::add_up(-x, 1.f), bvh::multiply_down(x, 2.f));
    """)
    def directed(x: float) -> wp.vec4: ...

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(x: wp.array(dtype=float), output: wp.array(dtype=wp.vec4)):
        output[0] = directed(x[0])

    wp.set_module_options({"extra_build_options": FP32.native.to_build_options()}, module=evaluate.module)
    output = wp.empty(1, dtype=wp.vec4, device=device)
    wp.launch(evaluate, 1, inputs=[wp.array([np.inf], dtype=float, device=device)],
              outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy()[0], [np.inf, np.inf, -np.inf, np.inf])
