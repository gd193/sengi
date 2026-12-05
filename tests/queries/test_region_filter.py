"""Triangle fixtures with rational intersection certificates."""
from fractions import Fraction

import jax
import numpy as np
import pytest
from sengi.util.precision import CFP32, FP32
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

@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
@pytest.mark.parametrize("vertices,lower,upper,weights,direction", TRIANGLE_CASES)
@pytest.mark.parametrize("scale", [Q(1), Q(1, 2**32), Q(2**30)], ids=["normal", "tiny", "wide"])
def test_triangle_box_rational_certificates(arithmetic, vertices, lower, upper, weights, direction, scale):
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
    any_call = bind(index.spec, mode="any", arithmetic=arithmetic)
    count_call = bind(index.spec, mode="count", arithmetic=arithmetic)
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


# The triangle covers x >= 0, y >= 0, x + y <= 2 on z = 0.
INTERIOR_LO = (0.25, 0.25, -0.25)
INTERIOR_HI = (0.5, 0.5, 0.25)
SEPARATED_LO = (1.25, 1.25, -0.25)
SEPARATED_HI = (1.5, 1.5, 0.25)


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
@pytest.mark.parametrize("scale,origin,edge_y,lower,upper,hit", [
    pytest.param(1, 0, 0, INTERIOR_LO, INTERIOR_HI, 1, id="certified-hit"),
    pytest.param(1, 0, 0, SEPARATED_LO, SEPARATED_HI, 0, id="certified-miss"),
    pytest.param(1, 0, 0, (0.25, 0.25, 0), INTERIOR_HI, 1, id="closed-face"),
    pytest.param(2.0**-30, 0, 0, INTERIOR_LO, INTERIOR_HI, 1, id="small-guard-scale"),
    pytest.param(2.0**29, 0, 0, INTERIOR_LO, INTERIOR_HI, 1, id="large-guard-scale"),
    pytest.param(2.0**19, 2.0**40, 0, INTERIOR_LO, INTERIOR_HI, 1, id="large-shift"),
])
def test_triangle_region_precision(arithmetic, scale, origin, edge_y, lower, upper, hit):
    vertices = np.asarray([(0, 0, 0), (2, edge_y, 0), (0, 2, 0)], dtype=np.float64)
    vertices = (origin + scale * vertices).astype(np.float32)
    lower = np.asarray([origin + scale * np.asarray(lower)], dtype=np.float32)
    upper = np.asarray([origin + scale * np.asarray(upper)], dtype=np.float32)
    primitive = Triangles3()
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    query = bind(index.spec, mode="count", arithmetic=arithmetic)
    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry,
                 lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3),
                 out: wp.array(dtype=int)):
        count, status = wp.static(query.device)(lo[0], hi[0], tree, geometry)
        out[0] = count
        out[1] = status

    device = wp.device_from_jax(jax.devices()[0])
    tree, geometry = index.data
    inputs = [device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device),
              wp.array(lower, dtype=wp.vec3, device=device), wp.array(upper, dtype=wp.vec3, device=device)]
    result, = run_kernel(evaluate, 1, inputs, [(2, int)], queries=(query,), device=device)
    np.testing.assert_array_equal(result, [hit, 1])


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_edge_axis_translation_resolves_rational_separation(arithmetic):
    # Sphere/large, seed 404, query 121590 and input triangle 11914.
    vertices = np.array([
        [-0.37146124243736267, -0.9284484386444092, 0.0],
        [-0.39277759194374084, -0.9190406799316406, 0.03301428258419037],
        [-0.40335536003112793, -0.9150434136390686, 0.0],
    ], np.float32)
    lower = np.array([-1.2563276290893555, -1.9248086214065552, 0.012773275375366211], np.float32)
    upper = np.array([-0.25632768869400024, -0.9248086214065552, 1.0127732753753662], np.float32)
    lo, hi = [[Q(float(x)) for x in bounds] for bounds in (lower, upper)]
    a, b, c = [[Q(float(x)) for x in vertex] for vertex in vertices]
    dy, dz = b[1] - a[1], b[2] - a[2]

    def project(p):
        return dz * (p[1] - lo[1]) - dy * (p[2] - lo[2])

    box_min = project((lo[0], lo[1], hi[2]))
    box_max = project((lo[0], hi[1], lo[2]))
    separating_gap = min(project(p) for p in (a, b, c)) - box_max
    assert separating_gap == Q(1090917, 562949953421312)
    permanent = max(abs(dz * (p[1] - lo[1])) + abs(dy * (p[2] - lo[2])) for p in (a, b, c))
    permanent = max(permanent, box_max, abs(box_min))
    unit = Q(1, 2**24)
    assert 64 * unit**2 * permanent < separating_gap < unit * permanent
    # The translated upper support uses the same corner relative to a.
    # Rounding its endpoint deltas and two products has depth at most four.
    translated_permanent = abs(dz * (hi[1] - a[1])) + abs(dy * (lo[2] - a[2]))
    assert separating_gap > 4 * unit / (1 - 4 * unit) * translated_permanent

    primitive = Triangles3()
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    query = bind(index.spec, arithmetic=arithmetic, mode="count")
    np.testing.assert_array_equal(query(index.data, lower, upper), [0, 1])
