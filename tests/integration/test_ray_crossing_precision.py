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
