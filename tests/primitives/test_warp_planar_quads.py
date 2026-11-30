"""Analytic planar quad contracts and triangle capability parity."""
import jax
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi import bvh
from sengi.boundary.data import BoundaryCore
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.robin import prepare_robin
from sengi.boundary.sampling import prepare_boundary_sample
from sengi.bvh.device_tree import DeviceTree
from sengi.metrics.nearest import Angular, PredicateContext, Silhouette
from sengi.primitives import PlanarQuads3, Triangles3
from sengi.queries import (
    boundary_sample, classification, knn, nearest, radius, rays, region, region_classify,
    robin_radius, silhouette, star_radius,
)
from tests.support._warp_device import device_payload, run_kernel


CUBE = np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                   [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], np.float32)
FACES = np.asarray([[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5],
                    [2, 3, 7, 6], [3, 0, 4, 7]])


def test_validation_on_packed_vertices():
    primitive = PlanarQuads3()
    face = CUBE[:4].copy()
    order = [[0, 1, 2, 3]]
    np.testing.assert_array_equal(primitive.indexed(face, order).vertices, face)
    primitive.indexed(face, [[3, 2, 1, 0]])
    primitive.indexed(face, np.empty((0, 4), int))
    face[3, 2] = np.nextafter(np.float32(0), np.float32(1))
    with pytest.raises(ValueError, match="coplanar"):
        primitive.indexed(face, order)
    face[3, 2] = 0
    with pytest.raises(ValueError, match="convex"):
        primitive.indexed(face, [[0, 2, 1, 3]])
    face[3] = [.75, .5, 0]
    with pytest.raises(ValueError, match="convex"):
        primitive.indexed(face, order)


def test_unsupported_capabilities():
    primitive = PlanarQuads3()
    with pytest.raises(TypeError):
        Angular().bind(primitive)
    with pytest.raises(TypeError):
        Silhouette().bind(primitive, PredicateContext(wp.vec3))


@pytest.mark.parametrize("primitive", [Triangles3(), PlanarQuads3()])
@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_closed_cube_queries(primitive, builder):
    quad = isinstance(primitive, PlanarQuads3)
    faces = FACES if quad else FACES[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    source = primitive.indexed(CUBE, faces[::-1].copy())
    index = bvh.build(primitive, source, builder=builder, config=bvh.Config(leaf_size_threshold=1))
    spec = index.spec
    data = index.data
    boundary = prepare_boundary(index, source)
    assert boundary.core.indices is data.geometry.indices
    assert boundary.core.vertices is data.geometry.vertices
    assert len(boundary.silhouette.feature_a) == (12 if quad else 18)

    points = np.asarray([[.2, .3, .4], [-.2, .3, .4], [1, .3, .4], [1, 1, 1]], np.float32)
    classify = classification.bind(spec)
    assert classification.bind(spec, primitive.classification) is classify
    signs, status = jax.jit(jax.vmap(lambda point: classify(boundary, point)))(points)
    np.testing.assert_array_equal(signs, [-1, 1, 0, 0])
    np.testing.assert_array_equal(status, 1)

    region_query = region.bind(spec, mode="any", policy=primitive.region)
    np.testing.assert_array_equal(region_query(data, points, points)[0], [0, 0, 1, 1])
    region_class = region_classify.bind(spec, primitive.region, primitive.classification)
    np.testing.assert_array_equal(region_class(boundary, points, points)[0], [1, -1, 0, 0])

    distance = nearest.bind(spec)
    position, value, ids, status = jax.jit(distance)(data, points, np.asarray([.2, .2, 0, 0], np.float32))
    np.testing.assert_allclose(position, [[0, .3, .4], [0, .3, .4], [1, .3, .4], [1, 1, 1]], atol=2e-7)
    np.testing.assert_allclose(value, [.2, .2, 0, 0], atol=2e-7)
    np.testing.assert_array_equal(status, 1)
    assert np.all(np.asarray(ids) >= 0)
    assert knn.bind(spec, 2)(data, points[1], .2)[2] >= 1
    assert radius.bind(spec, mode="count")(data, points[1], .2)[0] >= 1

    o, d = np.asarray([-1, .3, .4], np.float32), np.asarray([1, 0, 0], np.float32)
    assert rays.bind(spec, "first")(data, o, d, 1.)[0] == 1
    assert rays.bind(spec, "any")(data, o, d, 1.)[0] == 1
    assert rays.bind(spec, "count")(data, o, d, 2.)[0] == 2
    times, ray_ids, count, status = rays.bind(spec, "all")(data, o, d, 2., max_hits=3)
    np.testing.assert_array_equal(np.sort(times), [1., 2., np.inf])
    np.testing.assert_array_equal([count, status], [2, 1])
    assert len(np.unique(ray_ids)) == 3

    sampler = boundary_sample.bind(spec, primitive.measure)
    sampling = prepare_boundary_sample(spec, boundary, primitive.measure)
    sample, normal, pdf, _, status = sampler(sampling, points[0], np.inf, [.4, .36, .25])
    np.testing.assert_allclose(pdf, 1 / 6, rtol=3e-6)
    np.testing.assert_allclose(np.linalg.norm(normal), 1)
    assert status == 1 and np.any(np.isin(sample, [0, 1]))

    _, visible, _, visible_status = silhouette.bind(spec, features=primitive.silhouette_features)(
        boundary, [-1, -.5, .4], 4.)
    star, star_status = star_radius.bind(spec)(boundary, [-1, -.5, .4], 4.)
    assert visible_status == star_status == 1
    np.testing.assert_allclose(star, visible)
    robin, status = robin_radius.bind(spec)(prepare_robin(boundary, np.inf), points[1], 4.)
    assert status == 1
    np.testing.assert_allclose(robin, .2, atol=1e-6)

    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry, core: BoundaryCore, outputs: wp.array(dtype=int)):
        point = wp.vec3(1., .3, .4)
        value, status = wp.static(classify.device)(point, tree, geometry, core)
        overlap, region_status = wp.static(region_query.device)(point, point, tree, geometry)
        label, box_status = wp.static(region_class.device)(point, point, tree, geometry, core)
        outputs[0] = int(value)
        outputs[1] = status
        outputs[2] = overlap
        outputs[3] = region_status
        outputs[4] = label
        outputs[5] = box_status

    device = wp.get_device("cuda:0")
    payloads = [(DeviceTree, data.tree), (Geometry, data.geometry), (BoundaryCore, boundary.core)]
    got, = run_kernel(evaluate, 1, [device_payload(schema, value, device) for schema, value in payloads],
                      [(6, int)], queries=(classify, region_query, region_class), device=device)
    np.testing.assert_array_equal(got, [0, 1, 1, 1, 0, 1])


def test_sliver_projection_and_closed_cap_ties():
    primitive = PlanarQuads3()
    width = 2.0**-16
    vertices = [[0, 0, 0], [1, 0, 0], [2, width, 0], [1, width, 0]]
    source = primitive.indexed(vertices, [[0, 1, 2, 3], [0, 3, 2, 1]])
    index = bvh.build(primitive, source)
    point = np.asarray([1, width / 2, .25], np.float32)
    cap = np.float32(.25)
    below = np.nextafter(cap, np.float32(0))

    closest, distance, face, status = nearest.bind(index.spec)(index.data, point, cap)
    np.testing.assert_array_equal(closest, [1, width / 2, 0])
    assert distance == cap and int(face) in (0, 1) and status == 1
    count = radius.bind(index.spec, mode="count")
    np.testing.assert_array_equal(count(index.data, point, cap), [2, 1])
    np.testing.assert_array_equal(count(index.data, point, below), [0, 0])


@pytest.mark.parametrize(("vertices", "point", "coefficient"), [
    ([[0, -1, 0], [1, -1, 0], [1, 1, 0], [0, 1, 0]], [2.**-40, 0, 2.**-45], 2.**45),
    ([[-2.**45, -10, 0], [2.**45, -10, 0], [2.**45, 10, 0], [-2.**45, 10, 0]], [0, 0, 1], 1.),
    # Widening alone loses the small offset when subtracting the edge origin.
    ([[-1, -1, 0], [1, 1, 0], [1, 2, 0], [-1, 0, 0]], [0, 2.**-55, 2.**-60], 2.**60),
], ids=["near-edge", "wide-rectangle", "exact-side"])
def test_interior_projection_preserves_robin_stationary_point(vertices, point, coefficient):
    primitive = PlanarQuads3()
    source = primitive.indexed(vertices, [[0, 1, 2, 3]])
    index = bvh.build(primitive, source)
    projected, _, _, status = nearest.bind(index.spec)(index.data, point)
    assert status == 1
    np.testing.assert_array_equal(projected, [point[0], point[1], 0])

    boundary = prepare_boundary(index, source)
    value, status = robin_radius.bind(index.spec)(prepare_robin(boundary, coefficient), point, np.inf)
    assert status == 1
    expected = 1.5 * np.sqrt(3 * point[2] / coefficient)
    np.testing.assert_allclose(value, expected, rtol=4e-6, atol=0)


def test_skew_face_projection_region_sampling_and_robin():
    primitive = PlanarQuads3()
    source = primitive.indexed([[0, 0, 0], [4, 0, 0], [3, 1, 0], [0, 2, 0]], [[0, 1, 2, 3]])
    index = bvh.build(primitive, source)
    bound = prepare_boundary(index, source)
    q = np.asarray([[1, .75, 2], [4, 1, 2], [0, -.25, 0]], np.float32)
    points, _, _, status = nearest.bind(index.spec)(index.data, q)
    np.testing.assert_allclose(points, [[1, .75, 0], [3.5, .5, 0], [0, 0, 0]], atol=2e-6)
    np.testing.assert_array_equal(status, 1)
    tests = np.asarray([[4, 1, 0], [3.5, .5, 0], [3, 1, 0], [0, 0, 1]], np.float32)
    np.testing.assert_array_equal(region.bind(index.spec)(index.data, tests, tests)[0], [0, 1, 1, 0])
    assert len(bound.silhouette.feature_a) == 4
    with pytest.raises(ValueError, match="manifold"):
        invalid = primitive.indexed(source.vertices, [[0, 1, 2, 3]] * 3)
        prepare_boundary(bvh.build(primitive, invalid), invalid)
    _, status = classification.bind(index.spec)(bound, q)
    np.testing.assert_array_equal(status, -1)

    sample = boundary_sample.bind(index.spec)
    sampling = prepare_boundary_sample(index.spec, bound)
    _, normal, pdf, _, status = sample(sampling, q[0], np.inf, [.5, .5, .25])
    np.testing.assert_array_equal(normal, [0., 0., 1.])
    np.testing.assert_allclose(pdf, .2)
    assert status == 1
    robin = robin_radius.bind(index.spec)
    for coefficient, expected in [(0., 20.), (1., 1.5 * np.sqrt(6)), (np.inf, 2.)]:
        value, status = robin(prepare_robin(bound, coefficient), q[0], 20.)
        assert status == 1
        if coefficient == 0:
            # Open feature edges have opposing normals and remain eligible.
            np.testing.assert_allclose(value, np.hypot(2., .75), rtol=8e-6)
        else:
            np.testing.assert_allclose(value, min(expected, np.hypot(2., .75)), rtol=8e-6)


def test_shared_edges_closed_intervals_and_overflow():
    primitive = PlanarQuads3()
    vertices = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]]
    source = primitive.indexed(vertices, [[0, 1, 4, 3], [1, 2, 5, 4]])
    index = bvh.build(primitive, source, config=bvh.Config(leaf_size_threshold=1))
    spec = index.spec
    first = rays.bind(spec, "first", ops=primitive.ray)
    all_hits = rays.bind(spec, "all")
    count = rays.bind(spec, "count")
    origins = np.asarray([[1, .5, 1], [1, .5, 1], [1, .5, 1], [.5, .5, 0]], np.float32)
    directions = np.asarray([[0, 0, -1]] * 3 + [[1, 0, 0]], np.float32)
    next_time = np.nextafter(np.float32(1.), np.float32(np.inf))
    exact = np.asarray([1, next_time, 0, 0], np.float32)
    limit = np.asarray([1, 2, np.nextafter(np.float32(1.), np.float32(0.)), 2], np.float32)
    times, _, counts, statuses = all_hits(index.data, origins, directions, limit, min_t=exact, max_hits=2)
    np.testing.assert_array_equal(counts, [1, 0, 0, 0])
    np.testing.assert_array_equal(statuses, [1, 0, 0, 0])
    assert times[0, 0] == 1
    np.testing.assert_array_equal(first(index.data, origins, directions, limit, min_t=exact)[3], statuses)

    # Compute the plane hit of an excess time without rounding it to an
    # output field. Counting it remains possible with a subnormal direction.
    tiny = float(np.float32(2.**-130))
    o = np.asarray([.5, .5, 1], np.float32)
    d = np.asarray([0, 0, -tiny], np.float32)
    assert count(index.data, o, d, np.inf)[0] == 1
    assert all_hits(index.data, o, d, np.inf, max_hits=2)[-1] == -1

    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry, hits: wp.array(dtype=int), statuses: wp.array(dtype=int)):
        wp.static(count.device)(wp.vec3(1., .5, 1.), wp.vec3(0., 0., -1.), 1., 1., -1,
                                tree, geometry, hits, statuses, 0)

    device = wp.get_device("cuda:0")
    args = [device_payload(DeviceTree, index.data.tree, device),
            device_payload(Geometry, index.data.geometry, device)]
    hits, status = run_kernel(evaluate, 1, args, [(1, int), (1, int)], queries=(count,), device=device)
    assert hits[0] == status[0] == 1


@pytest.mark.parametrize("near_first", [False, True])
def test_first_ray_orders_correctly_rounded_times(near_first):
    def face(radius, offset):
        return [[x, y, x + offset] for x, y in
                [(-radius, -radius), (radius, -radius), (radius, radius), (-radius, radius)]]

    primitive = PlanarQuads3()
    far, near = face(64, 0), face(1, -2.**-21)
    source = primitive.indexed(near + far if near_first else far + near,
                               [[0, 1, 2, 3], [4, 5, 6, 7]])
    index = bvh.build(primitive, source, config=bvh.Config(leaf_size_threshold=4))
    assert int(index.data.tree.node_leaf_count[0]) == 2
    np.testing.assert_array_equal(index.data.tree.prim_ids, [0, 1])
    origin, direction = [0, 0, -2 - 2.**-20], [0, 0, 1]
    time, face_id, hit, status = rays.bind(index.spec, "first")(index.data, origin, direction)
    assert hit and status == 1
    assert face_id == (0 if near_first else 1)
    assert time == 2 + 2.**-21
    times, ids, count, status = rays.bind(index.spec, "all")(
        index.data, origin, direction, max_hits=2)
    assert count == 2 and status == 1
    np.testing.assert_array_equal(np.asarray(times)[np.argsort(ids)],
                                  [2 + 2.**-21, 2 + 2.**-20] if near_first else
                                  [2 + 2.**-20, 2 + 2.**-21])


@pytest.mark.parametrize(("height", "origin_z", "direction_z", "expected"), [
    (2.**-23, -2., 1., 2.),
    (3 * 2.**-23, -2., 1., 2. + 2.**-21),
    (2.**-149, 0., 2., 0.),
    (3 * 2.**-149, 0., 2., 2.**-148),
])
def test_ray_time_rounds_midpoints_to_even(height, origin_z, direction_z, expected):
    primitive = PlanarQuads3()
    source = primitive.indexed([[-1, -1, height], [1, -1, height],
                                [1, 1, height], [-1, 1, height]], [[0, 1, 2, 3]])
    index = bvh.build(primitive, source)
    time, _, hit, status = rays.bind(index.spec, "first")(
        index.data, [0, 0, origin_z], [0, 0, direction_z])
    assert hit and status == 1
    np.testing.assert_array_equal(time, np.float32(expected))


def test_sampling_weights_for_cancellation_in_area_vector():
    primitive = PlanarQuads3()
    e = float(np.float32(1.01e-14))
    area = 2 * e * np.sqrt(6)
    vertices = [[0, e, 2*e], [1, 1, 1], [0, -e, -2*e], [-1, -1, -1],
                [0, 0, 2], [1, 0, 2], [1, area, 2], [0, area, 2]]
    source = primitive.indexed(vertices, [[0, 1, 2, 3], [4, 5, 6, 7]])
    index = bvh.build(primitive, source, config=bvh.Config(leaf_size_threshold=4))
    boundary = prepare_boundary(index, source)
    normals = [np.asarray([-1, 2, -1]) / np.sqrt(6), [0, 0, 1]]
    order = np.argsort(index.data.tree.prim_ids)
    np.testing.assert_allclose(np.asarray(boundary.core.primitive_normal)[order], normals, rtol=2e-7)
    np.testing.assert_allclose(boundary.core.primitive_measure, area, rtol=2e-7)

    sampling = prepare_boundary_sample(index.spec, boundary)
    _, normal, pdf, ids, status = boundary_sample.bind(index.spec)(
        sampling, np.zeros((2, 3), np.float32), np.inf, [[.1, .3, .7], [.9, .3, .7]])
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_array_equal(np.sort(ids), [0, 1])
    np.testing.assert_allclose(np.asarray(normal)[np.argsort(ids)], normals, rtol=2e-7)
    np.testing.assert_allclose(np.asarray(pdf) * area, .5, rtol=2e-7)


def test_robin_face_thresholds_against_analytic_surface_objective():
    from sengi.metrics.robin import CoefficientMeta

    primitive = PlanarQuads3()
    source = primitive.indexed([[-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0]],
                               [[0, 1, 2, 3]])
    index = bvh.build(primitive, source)
    boundary = prepare_boundary(index, source)
    query = robin_radius.bind(index.spec)
    Geometry = primitive.data_type
    bound_face = query.ops.leaf.bound

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(geometry: Geometry, core: BoundaryCore, coeff: CoefficientMeta,
                 output: wp.array(dtype=float)):
        output[0] = wp.static(bound_face)(wp.vec3(0., 0., 1.), geometry, core, coeff, 0, 1, 10000.)

    device = wp.get_device("cuda:0")
    payloads = [device_payload(Geometry, index.data.geometry, device),
                device_payload(BoundaryCore, boundary.core, device)]
    for coefficient in (0., .004, .01, .5, 3., 4., np.inf):
        if coefficient * 201 <= 1:
            expected = 10000.
        elif np.isinf(coefficient):
            expected = 1.
        else:
            r2 = np.clip(3 / coefficient, 1., 201.)
            expected = r2 / (1 - 1 / (coefficient * r2))**2
        meta = prepare_robin(boundary, coefficient)
        output, = run_kernel(evaluate, 1, [*payloads, device_payload(CoefficientMeta, meta.coefficients, device)],
                             [(1, float)], queries=(query,), device=device)
        np.testing.assert_allclose(output[0], expected, rtol=1.2e-5)
