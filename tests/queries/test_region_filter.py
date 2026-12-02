"""Triangle fixtures with rational intersection certificates."""
from fractions import Fraction

import jax
import numpy as np
import pytest
import warp as wp

from sengi import bvh
from sengi.bvh.device_tree import DeviceTree
from sengi.primitives import Triangles3
from sengi.queries.region import bind
from tests.support._warp_device import device_payload, run_kernel


Q = Fraction
DELTA = Q(1, 2**20)

# Positive fixtures give witness weights. Negative fixtures give a strict
# separating direction. The certificates are checked against exact dyadics.
TRIANGLE_CASES = [
    pytest.param(
        [(0, 0, 0), (2, 0, 0), (0, 2, 0)],
        [(Q(1, 4), Q(1, 4), 0), (Q(5, 4), Q(5, 4), -Q(1, 4))],
        [(Q(1, 2), Q(1, 2), Q(1, 4)), (Q(3, 2), Q(3, 2), Q(1, 4))],
        [(Q(3, 4), Q(1, 8), Q(1, 8)), None], (1, 1, 0),
        id="face-and-edge-axis-separation",
    ),
    pytest.param(
        [(-1, 1, -1), (1, -1, -1), (0, 0, 2)],
        [(0, 0, 0), (DELTA, 0, 0)], [(Q(1, 2), Q(1, 2), 1)] * 2,
        [(Q(1, 4), Q(1, 4), Q(1, 2)), None], (1, 1, 0),
        id="box-edge",
    ),
    pytest.param(
        [(-2, 1, 1), (1, -2, 1), (1, 1, -2)],
        [(0, 0, 0), (DELTA, 0, 0)], [(Q(1, 2),) * 3] * 2,
        [(Q(1, 3),) * 3, None], (1, 1, 1),
        id="box-corner",
    ),
    pytest.param(
        [(-2, 1, 1), (1, -2, 1), (1, 1, -2)],
        [(-Q(1, 8),) * 3, (Q(1, 8),) * 3, (0, 0, 0)],
        [(Q(1, 4),) * 3, (Q(1, 4),) * 3, (0, 0, 0)],
        [(Q(1, 3),) * 3, None, (Q(1, 3),) * 3], (1, 1, 1),
        id="plane-overlap-separation-and-point-contact",
    ),
    pytest.param(
        [(-2, 1, 1), (1, -2, 1), (1, 1, -2)],
        [(-2, 1, 1), (-2 - DELTA, 1, 1)],
        [(-2, 1, 1), (-2 - DELTA, 1, 1)],
        [(1, 0, 0), None], (-1, 0, 0),
        id="packed-vertex-contact",
    ),
    pytest.param(
        [(-1, 1, 0), (1, -1, 0), (2, -2, 0)],
        [(0, 0, -Q(1, 4)), (DELTA, 0, -Q(1, 4))],
        [(Q(1, 2), Q(1, 2), Q(1, 4))] * 2,
        [(Q(1, 2), Q(1, 2), 0), None], (1, 1, 0),
        id="collinear-triangle",
    ),
    pytest.param(
        [(-1, -DELTA, Q(1, 4)), (1, DELTA, Q(1, 4)), (1, DELTA, Q(3, 4))],
        [(Q(1, 4), DELTA / 4, Q(1, 4)), (Q(1, 4), 3 * DELTA / 4, Q(1, 4))],
        [(Q(1, 2), DELTA / 2, Q(1, 2)), (Q(1, 2), DELTA, Q(1, 2))],
        [(Q(3, 8), Q(3, 8), Q(1, 4)), None], (-DELTA, 1, 0),
        id="nearly-parallel",
    ),
]

@pytest.mark.parametrize("vertices,lower,upper,weights,direction", TRIANGLE_CASES)
@pytest.mark.parametrize("scale", [Q(1), Q(1, 2**42), Q(2**30)], ids=["normal", "tiny", "wide"])
def test_filtered_triangle_box_certificates(vertices, lower, upper, weights, direction, scale):
    primitive = Triangles3()
    def array_and_rationals(rows):
        rationals = [[Q(x) * scale for x in row] for row in rows]
        array = np.asarray(rationals, dtype=np.float32)
        assert rationals == [[Q(float(x)) for x in row] for row in array]
        return array, rationals

    packed, vertices = array_and_rationals(vertices)
    lower_array, lower = array_and_rationals(lower)
    upper_array, upper = array_and_rationals(upper)
    values = []
    for lo, hi, witness in zip(lower, upper, weights, strict=True):
        if witness is not None:
            assert sum(witness) == 1 and all(w >= 0 for w in witness)
            point = [sum(w * vertex[i] for w, vertex in zip(witness, vertices, strict=True))
                     for i in range(3)]
            assert all(lo[i] <= point[i] <= hi[i] for i in range(3))
            values.append(1)
        else:
            max_polygon = max(sum(a * x for a, x in zip(direction, vertex, strict=True))
                              for vertex in vertices)
            min_box = sum(a * (l if a >= 0 else h) for a, l, h in zip(direction, lo, hi, strict=True))
            assert max_polygon < min_box
            values.append(0)

    index = bvh.build(primitive, primitive.indexed(packed, [list(range(len(packed)))]))
    any_call = bind(index.spec, mode="any")
    count_call = bind(index.spec, mode="count")
    expected = (values, [1] * len(values))
    for query in (any_call, count_call):
        actual = jax.jit(query)(index.data, lower_array, upper_array)
        np.testing.assert_array_equal(actual, expected)

    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry,
                 lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3),
                 out: wp.array2d(dtype=int)):
        i = wp.tid()
        a, s = wp.static(any_call.device)(lo[i], hi[i], tree, geometry)
        c, t = wp.static(count_call.device)(lo[i], hi[i], tree, geometry)
        out[i, 0] = a
        out[i, 1] = s
        out[i, 2] = c
        out[i, 3] = t

    device = wp.device_from_jax(jax.devices()[0])
    tree, geometry = index.data
    inputs = [device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device),
              wp.array(lower_array, dtype=wp.vec3, device=device),
              wp.array(upper_array, dtype=wp.vec3, device=device)]
    results, = run_kernel(evaluate, len(lower), inputs, [((len(lower), 4), int)],
                          queries=(any_call, count_call), device=device)
    np.testing.assert_array_equal(results.T, (*expected, *expected))


@wp.func_native("return bvh::triangle_region_filter({a, b, c}, lo, hi);")
def certificate(a: wp.vec3, b: wp.vec3, c: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> int: ...


# The triangle covers x >= 0, y >= 0, x + y <= 2 on z = 0.
INTERIOR_LO = (0.25, 0.25, -0.25)
INTERIOR_HI = (0.5, 0.5, 0.25)
SEPARATED_LO = (1.25, 1.25, -0.25)
SEPARATED_HI = (1.5, 1.5, 0.25)


@pytest.mark.parametrize("scale,origin,edge_y,lower,upper,decision,hit", [
    pytest.param(1, 0, 0, INTERIOR_LO, INTERIOR_HI, 1, 1, id="certified-hit"),
    pytest.param(1, 0, 0, SEPARATED_LO, SEPARATED_HI, 0, 0, id="certified-miss"),
    pytest.param(1, 0, 0, (0.25, 0.25, 0), INTERIOR_HI, -1, 1, id="closed-face"),
    pytest.param(2.0**-30, 0, 0, INTERIOR_LO, INTERIOR_HI, 1, 1, id="small-guard-scale"),
    pytest.param(2.0**29, 0, 0, INTERIOR_LO, INTERIOR_HI, 1, 1, id="large-guard-scale"),
    pytest.param(2.0**-147, 0, 0, INTERIOR_LO, INTERIOR_HI, -1, 1, id="all-subnormal"),
    pytest.param(2.0**-147, 0, 0, SEPARATED_LO, SEPARATED_HI, -1, 0, id="all-subnormal-miss"),
    # The first edge's subnormal y component gives a nonzero x cross-axis.
    # Its support gaps are below the margin, so the certificate must defer.
    pytest.param(1, 0, 2.0**-149, INTERIOR_LO, INTERIOR_HI, -1, 1, id="subnormal-edge"),
    pytest.param(2.0**39, 2.0**60, 0, INTERIOR_LO, INTERIOR_HI, -1, 1, id="huge-shift"),
    # Both box endpoints are finite, but the x width is greater than FLT_MAX.
    pytest.param(1, 0, 0, (-3 * 2.0**126, 0.25, -0.25), (3 * 2.0**126, 0.5, 0.25),
                 -1, 1, id="overflowing-width"),
])
def test_triangle_region_filter_decision(scale, origin, edge_y, lower, upper, decision, hit):
    vertices = np.asarray([(0, 0, 0), (2, edge_y, 0), (0, 2, 0)], dtype=np.float64)
    vertices = (origin + scale * vertices).astype(np.float32)
    lower = np.asarray([origin + scale * np.asarray(lower)], dtype=np.float32)
    upper = np.asarray([origin + scale * np.asarray(upper)], dtype=np.float32)
    primitive = Triangles3()
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    query = bind(index.spec, mode="count")
    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry,
                 lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3),
                 out: wp.array(dtype=int)):
        out[0] = certificate(geometry.a[0], geometry.b[0], geometry.c[0], lo[0], hi[0])
        count, status = wp.static(query.device)(lo[0], hi[0], tree, geometry)
        out[1] = count
        out[2] = status

    device = wp.device_from_jax(jax.devices()[0])
    tree, geometry = index.data
    inputs = [device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device),
              wp.array(lower, dtype=wp.vec3, device=device), wp.array(upper, dtype=wp.vec3, device=device)]
    result, = run_kernel(evaluate, 1, inputs, [(3, int)], queries=(query,), device=device)
    np.testing.assert_array_equal(result, [decision, hit, 1])
