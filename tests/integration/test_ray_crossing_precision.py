"""Dense analytic crossing fixtures evaluated by the CUDA ray capabilities."""

import numpy as np
import pytest
import warp as wp

from sengi import bvh
from sengi.primitives.segments import Segments2
from sengi.primitives.triangles import Triangles3
from sengi.primitives.triangles.crossings import native_triangle_crossing
from sengi.queries.rays import bind
from sengi.warp.device import configure_query_kernel


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("interior", [False, True], ids=["vertex", "centroid"])
def test_triangle_wide_and_closed_interval_sweep(interior):
    primitive = Triangles3()
    prepare = primitive.space.prepare_ray

    @wp.kernel(module="unique", enable_backward=False)
    def check(multipliers: wp.array(dtype=int), times: wp.array(dtype=float),
              direction: wp.vec3, interior: bool,
              timed: wp.array(dtype=wp.vec4), untimed: wp.array(dtype=wp.vec2)):
        i = wp.tid()
        m, t = float(multipliers[i]), times[i]
        ray = wp.static(prepare)(wp.vec3(0.0), direction)
        a = t * direction
        u = direction + wp.vec3(m, m, 2.0 * m - 1.0)
        v = 2.0 * direction + wp.vec3(m + 1.0, m + 1.0, 2.0 * m + 1.0)
        b, c = a + u, a + v
        if interior:
            b, c, a = a - v + 2.0 * u, a - u + 2.0 * v, a - u - v
        short = native_triangle_crossing(ray, 0.0, 0.99 * t, a, b, c, False, True)
        point = native_triangle_crossing(ray, t, t, a, b, c, False, True)
        wide = native_triangle_crossing(ray, 0.0, wp.inf, a, b, c, False, True)
        timed[i] = wp.vec4(short[1], point[1], point[0], wide[0])
        short = native_triangle_crossing(ray, 0.0, 0.99 * t, a, b, c, interior, False)
        point = native_triangle_crossing(ray, t, t, a, b, c, interior, False)
        untimed[i] = wp.vec2(short[1], point[1])

    # The edge determinant with direction is nonzero. The ray crosses at
    # t * direction, either at the first corner or at the centroid.
    m = np.arange(100_000, 3_100_000, 113, dtype=np.int32)
    times = np.repeat(np.array([3.0, 5.0, 7.0], np.float32), len(m))
    assert len(times) == 79_647
    expected = np.column_stack((np.zeros(len(times)), np.ones(len(times)), times, times))
    configure_query_kernel(check, bind(bvh.IndexSpec(primitive), "first"))
    with wp.ScopedDevice("cuda:0"):
        timed, untimed = wp.empty(len(times), dtype=wp.vec4), wp.empty(len(times), dtype=wp.vec2)
        wp.launch(check, len(times),
                  inputs=[wp.array(np.tile(m, 3), dtype=int), wp.array(times, dtype=float),
                          wp.vec3(1048575.0, 1048576.0, 1048573.0), interior],
                  outputs=[timed, untimed])
        np.testing.assert_array_equal(timed.numpy(), expected)
        np.testing.assert_array_equal(untimed.numpy(), expected[:, :2])


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_segment_endpoint_time_sweep():
    primitive = Segments2()
    Data, prepare, intersect = primitive.data_type, primitive.space.prepare_ray, primitive.ray.intersect

    @wp.kernel(module="unique", enable_backward=False)
    def check(starts: wp.array(dtype=wp.vec2), ends: wp.array(dtype=wp.vec2),
              directions: wp.array(dtype=wp.vec2), bounds: wp.array(dtype=float),
              result: wp.array(dtype=wp.vec2), point: wp.array(dtype=wp.vec2)):
        i = wp.tid()
        data = Data()
        data.a = starts
        data.b = ends
        direction = directions[i]
        ray = wp.static(prepare)(-direction, direction)
        result[i] = wp.static(intersect)(ray, 0.0, wp.inf, data, i, False, True)
        t = bounds[i]
        point[i] = wp.static(intersect)(ray, t, t, data, i, False, True)

    # The near endpoint has exact time 1 + factor * 2**-exponent.
    # The far endpoint differs from the ray line by a determinant of unit magnitude.
    starts, ends, directions, times, exact_point = [], [], [], [], []
    for bits in (19, 20, 21, 22):
        n = 2**bits
        d = np.array([n, n - 1], np.float32)
        far = np.array([n + 1, n], np.float32)
        for exponent in range(10, 52):
            for factor in (3, 5, 7):
                if n * factor > 2**24:
                    continue
                near = np.ldexp(factor * d, -exponent)
                for a, b, direction in ((near, far, d), (far, near, d),
                                        (near[::-1], far[::-1], d[::-1]),
                                        (far[::-1], near[::-1], d[::-1])):
                    starts.append(a)
                    ends.append(b)
                    directions.append(direction)
                    exact = 1 + factor * 2.0**(-exponent)
                    times.append(np.float32(exact))
                    exact_point.append(float(times[-1]) == exact)

    assert len(times) == 1_680
    configure_query_kernel(check, bind(bvh.IndexSpec(primitive), "first"))
    with wp.ScopedDevice("cuda:0"):
        result = wp.empty(len(times), dtype=wp.vec2)
        point = wp.empty_like(result)
        wp.launch(check, len(times),
                  inputs=[wp.array(np.asarray(values, np.float32), dtype=wp.vec2)
                          for values in (starts, ends, directions)] +
                         [wp.array(np.asarray(times, np.float32), dtype=float)],
                  outputs=[result, point])
        actual = result.numpy()
        np.testing.assert_array_equal(actual[:, 1], 1)
        np.testing.assert_array_equal(actual[:, 0], np.asarray(times, np.float32))

    exact_point = np.asarray(exact_point, dtype=bool)
    endpoints = point.numpy()
    np.testing.assert_array_equal(endpoints[:, 1], exact_point)
    np.testing.assert_array_equal(endpoints[exact_point, 0], np.asarray(times)[exact_point])


_RAY_MODES = ["first", "any", "count", "all"]


def _check_bound_crossing(index, mode, origin, direction, lo, hi, time):
    kwargs = {"max_hits": 1} if mode == "all" else {}
    result = bind(index.spec, mode)(
        index.data, np.asarray(origin, dtype=np.float32), np.asarray(direction, dtype=np.float32),
        np.float32(hi), min_t=np.float32(lo), **kwargs,
    )
    hit = int(time is not None)
    np.testing.assert_array_equal(result[-1], hit)
    if mode in ("first", "all"):
        np.testing.assert_array_equal(result[2], hit)
        np.testing.assert_array_equal(result[1], 0 if hit else -1)
        if hit:
            np.testing.assert_array_equal(result[0], np.float32(time))
    else:
        np.testing.assert_array_equal(result[0], hit)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", _RAY_MODES)
@pytest.mark.parametrize(
    ("vertices", "origin", "direction", "lo", "hi", "time"),
    [
        pytest.param([(0, 0, 0), (-2, -2, 7), (-1, 5, 13)], (0, 0, 0), (1, 7, 6), 0, 10, None,
                     id="coplanar"),
        pytest.param([(0, 0, 0), (6, 2, 4), (18, 6, 12)], (0, 0, 0), (9, 4, 2), 0, 10, None,
                     id="zero-area"),
        pytest.param([(171277, 1, 7673488), (1, 171277, -7673465), (-171278, -171278, -23)],
                     (0, 0, 0), (0, 0, 1), 0, 0, 0, id="zero-time-cancellation"),
        pytest.param([(-2.0**-40, -1, 1), (-2.0**-40, 1, 1), (1, 0, 1 + 2.0**-23)],
                     (0, 0, -2.0**-24), (0, 0, 1), 1, 1, None, id="strictly-above-midpoint"),
        pytest.param([(-1, -1, 1), (-1, 1, 1), (1, 0, 1)],
                     (0, 0, -2.0**-24), (0, 0, 1), 1, 1, 1, id="midpoint-even-endpoint"),
        pytest.param([(-1, -1, 1), (-1, 1, 1), (1, 0, 1)],
                     (0, 0, -2.0**-24), (0, 0, 1), 1 + 2.0**-23, 1 + 2.0**-23, None,
                     id="midpoint-odd-endpoint"),
        pytest.param([(0, 0, 1), (2, 0, 1), (0, 2, 1)], (0.5, 0.5, -2.0**-25),
                     (0, 0, 1), 1, 1, 1, id="within-rounding-interval"),
        *[
            pytest.param([(3 * 2.0**-75, 0, 2.0**64), (0, 3 * 2.0**-75, 2.0**64),
                          (-2.0**-75, -2.0**-75, 6 * 2.0**64)],
                         (0, 0, 0), (0, 0, 2.0**64), lo, hi, 4, id=f"subnormal-edges-{lo}-{hi}")
            for lo, hi in ((4, 4), (0, 10))
        ],
        pytest.param([(2.0**-75, 0, 2.0**50), (0, 2.0**-74, 0),
                      (-1.5 * 2.0**-75, -1.5 * 2.0**-75, 0)],
                     (0, 0, 0), (0, 0, 2.0**50), 0, 0.48, 6 / 13, id="subnormal-edges-at-cap"),
        *[
            pytest.param([(s, 0, 2.0**-149), (0, s, 2.0**-149), (-s, -s, 2.0**-149)],
                         (0, 0, 0), (0, 0, 2**20), 0, 0, 0, id=f"rounds-to-zero-{s}")
            for s in (1, 2**16)
        ],
    ],
)
def test_triangle_ambiguous_closed_crossing(mode, vertices, origin, direction, lo, hi, time):
    primitive = Triangles3()
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    _check_bound_crossing(index, mode, origin, direction, lo, hi, time)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", _RAY_MODES)
@pytest.mark.parametrize("height", [1, 2])
@pytest.mark.parametrize(
    ("x", "origin", "direction", "time"),
    [
        (2, 2.0**-47 - 2.0**-71, 2 - 2.0**-23, 1 + 2.0**-23),
        (11184813 * 2.0**-23, -2.0**-47 + 2.0**-71, 11184811 * 2.0**-23, 1 + 2.0**-23),
    ],
    ids=["above-midpoint", "below-midpoint"],
)
def test_axis_aligned_segment_midpoint(mode, height, x, origin, direction, time):
    primitive = Segments2()
    index = bvh.build(primitive, primitive.data([[x, -1]], [[x, height]]))
    _check_bound_crossing(index, mode, (origin, 0), (direction, 0), 0, 8, time)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", _RAY_MODES)
def test_segment_subnormal_rounding_midpoint(mode):
    primitive = Segments2()
    x = 2.0**-120
    index = bvh.build(primitive, primitive.data([[x, -1]], [[x, 1]]))
    # The displacement has 24 bits of exponent separation, forcing
    # midpoint refinement for (2^-120 - 2^-144) / (2^30 - 2^6) = 2^-150.
    origin = (2.0**-144, 0)
    d = np.float32(2**30 - 2**6)
    for dx, time in (
        (np.nextafter(d, np.float32(0)), 2.0**-149),
        (d, 0),
        (np.nextafter(d, np.float32(np.inf)), 0),
    ):
        _check_bound_crossing(index, mode, origin, (dx, 0), 0, np.inf, time)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize(("sign", "mode"), [(1, mode) for mode in _RAY_MODES] +
                         [(-1, "count"), (-1, "all")])
def test_segment_overflow_rounding_midpoint(sign, mode):
    primitive = Segments2()
    x = sign * 2.0**120
    index = bvh.build(primitive, primitive.data([[x, -1]], [[x, 1]]))
    # With d = 2^-8 the displacement gives the midpoint ±(2^128 - 2^103).
    start = np.float32(sign * 2**95)
    direction = (2.0**-8, 0)
    lo, hi = (0, np.inf) if sign > 0 else (-np.inf, 0)
    _check_bound_crossing(index, mode, (np.nextafter(start, np.float32(sign * np.inf)), 0),
                          direction, lo, hi, sign * np.finfo(np.float32).max)
    if mode in ("first", "all"):
        kwargs = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(
            index.data, np.array([start, 0], np.float32), np.array(direction, np.float32),
            hi, min_t=lo, **kwargs,
        )
        np.testing.assert_array_equal(result[-1], -1)
    else:
        _check_bound_crossing(index, mode, (start, 0), direction, lo, hi, np.inf)
