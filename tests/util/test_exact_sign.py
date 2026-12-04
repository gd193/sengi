"""Exact signs on finite data, including the specified per-axis cutoff."""

from itertools import product

import numpy as np
import pytest

from tests.util.test_precision_ops import OPS, cuda, fraction, monomials, run_gpu

ADVERSARIAL_COUNT = 102_400
CASES = (
    ("orient2d_sign", 2, 3, 95),
    ("orient3d_sign", 3, 4, 54),
    ("det3_sign", 3, 3, 54),
)


def exact_sign(row, name, dimension):
    values = list(map(fraction, row.ravel()))
    total = sum(monomials(name.removesuffix("_sign"), values, dimension)[0])
    return (total > 0) - (total < 0)


def cutoff(points, width):
    exponent = np.frexp(abs(points))[1].astype(np.int16)
    zero = points == 0
    exponent[zero] = -1000
    mask = (exponent.max(axis=1, keepdims=True) - exponent > width) & ~zero
    return np.where(mask, np.float32(0), points), mask.any(axis=(1, 2))


def _degenerate(rng, dimension, rows, size):
    # Copies and exact linear combinations give a degenerate case before a
    # one-ULP change. Integer fixture magnitudes guarantee exact construction.
    points = rng.integers(-64, 65, (size, rows, dimension)).astype(np.float32)
    if dimension == 2:
        points[:, 2] = 2*points[:, 1] - points[:, 0]
    elif rows == 4:
        points[:, 3] = points[:, 1] + points[:, 2] - points[:, 0]
    else:
        points[:, 2] = points[:, 0] + points[:, 1]
    indices = np.arange(size)
    coordinate = indices % dimension
    move = indices % 5
    direction = np.where(move <= 2, np.float32(-np.inf), np.float32(np.inf))
    target = points[indices, -1, coordinate]
    points[indices, -1, coordinate] = np.where(move == 0, target, np.nextafter(target, direction))
    points[1::13, -1] = points[1::13, 0]
    points[2::13, [1, 2]] = points[2::13, [2, 1]]
    shift = rng.integers(-110, 110, (size, 1, dimension), dtype=np.int16)
    return np.ldexp(points, shift).astype(np.float32)


def _mixed_finite(rng, dimension, rows, size):
    bits = rng.integers(0, 0xff000000, (size, rows, dimension), dtype=np.uint32)
    # Construct only finite inputs while preserving signs and varied ranges.
    bits ^= np.where(bits & 0x7f800000 == 0x7f800000, np.uint32(0x00800000), np.uint32(0))
    data = bits.view(np.float32)
    data[::17, 0] = 0.0
    data[1::17, 1] = data[1::17, 0]
    return data


def _window_boundary(dimension, rows, width):
    lows, highs = ((-39, 56) if dimension == 2 else (-19, 35))
    pointsets = []
    for high, span in product((highs-1, highs, highs+1, 100), (width-1, width, width+1)):
        high_word, low_word = np.float32(2.0**high), np.float32(2.0**(high-span))
        full = [[high_word, high_word], [low_word, 0]]
        if dimension == 3:
            full = [full[0] + [0], full[1] + [0], [0, 0, 1]]
        if rows > dimension:
            full = [[0]*dimension, *full]
        pointsets.extend((full, [full[0], full[2], full[1], *full[3:]]))
    return np.array(pointsets, dtype=np.float32)


def _additional_cases(name, dimension, rows):
    tiny = 2.0**-27
    if name == "orient2d_sign":
        return np.array([[[tiny, tiny], [1, 1], [2, 2]],
                         [[tiny, 2*tiny], [1, 1], [2, 2]]], dtype=np.float32)
    plane = [[1, 0, 1], [0, 1, 1], [1, 1, 2]]
    if name == "orient3d_sign":
        return np.array([[[tiny, tiny, 2*tiny], *plane],
                         [[0, 0, tiny], *plane]], dtype=np.float32)
    unit = np.eye(dimension, dtype=np.float32)
    return np.array([np.ldexp(unit, -149), np.zeros((rows, dimension))], dtype=np.float32)


def _evaluate(cuda, points, expression, *, fast_math=False):
    packed = points.reshape(len(points), -1)
    return run_gpu(cuda, expression, packed, fast_math=fast_math)[:, 0].astype(np.int32)


@pytest.mark.parametrize("name,dimension,rows,width", CASES)
def test_adversarial_signs(cuda, name, dimension, rows, width):
    rng = np.random.default_rng(998)
    points = np.concatenate((
        _degenerate(rng, dimension, rows, 85_000),
        _mixed_finite(rng, dimension, rows, ADVERSARIAL_COUNT-85_000),
        _window_boundary(dimension, rows, width),
        _additional_cases(name, dimension, rows),
    ))
    retained, dropped = cutoff(points, width)
    expected = np.fromiter((exact_sign(case, name, dimension) for case in retained),
                           dtype=np.int32, count=len(points))
    result = _evaluate(cuda, points, OPS[name].fp32)
    np.testing.assert_array_equal(result, expected)
    stages = _evaluate(cuda, points, OPS[name].twin.replace("RECORD", "true"))
    np.testing.assert_array_equal(stages % 3 - 1, expected)
    counts = np.bincount(stages // 3, minlength=6)
    assert counts[0] and counts[1] and counts[4] and counts[5]
    assert counts[5] == dropped.sum()
    if name != "det3_sign":
        assert counts[3]
    if name == "orient2d_sign":
        assert counts[2]
    fast_points = np.concatenate((points[::17], points[-sample_tail(name):]))
    fast_expected = np.concatenate((expected[::17], expected[-sample_tail(name):]))
    np.testing.assert_array_equal(_evaluate(cuda, fast_points, OPS[name].fp32, fast_math=True),
                                  fast_expected)


def sample_tail(name):
    return 32 if name == "det3_sign" else 36


@pytest.mark.parametrize("name,dimension,rows,width", CASES)
def test_cutoff_can_change_original_sign(cuda, name, dimension, rows, width):
    p = [[2.0**100, 2.0**100], [2.0**-100, 0.0]]
    if dimension == 3:
        p = [p[0] + [0], p[1] + [0], [0, 0, 1]]
    if rows > dimension:
        p = [[0]*dimension, *p]
    points = np.array([p], dtype=np.float32)
    retained, dropped = cutoff(points, width)
    assert dropped[0]
    assert exact_sign(points[0], name, dimension) == -1
    assert exact_sign(retained[0], name, dimension) == 0
    assert _evaluate(cuda, points, OPS[name].fp32)[0] == 0
