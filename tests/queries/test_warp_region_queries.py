"""Exact region queries against independent CPU geometry checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import trimesh

wp = pytest.importorskip("warp")

from dataclasses import replace

from sengi.util.precision import CFP32, FP32
from sengi import bvh
from sengi.boundary.data import BoundaryCore
from sengi.boundary.prepare import prepare_boundary
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY, pack_built_tree
from sengi.primitives.discs import Discs2
from sengi.primitives.planar_quads import PlanarQuads3
from sengi.primitives.points.types import PointsData3
from sengi.primitives.points import Points2, Points3
from sengi.primitives.segments import Segments2, Segments3
from sengi.primitives.triangles import Triangles3
from sengi.metrics.nearest import Euclidean
from sengi.queries.knn import bind as bind_knn
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.overlap import bind as bind_overlap
from sengi.queries.radius import bind as bind_radius
from sengi.queries.rays import bind as bind_rays
from sengi.queries.region import (
    RegionIntersectionPolicy, bind as bind_region,
)
from sengi.queries.region_classify import bind as bind_region_classify
from tests.support._warp_device import device_payload, run_kernel  # noqa: E402


def test_points_random_count_limit_empty_invalid_and_jit():
    rng = np.random.default_rng(714)
    points = rng.uniform(-2, 2, (97, 3)).astype(np.float32)
    primitive = Points3()
    index = bvh.build(primitive, primitive.data(points))
    lo = rng.uniform(-2, 1, (31, 3)).astype(np.float32)
    hi = lo + rng.uniform(0, 1, (31, 3)).astype(np.float32)
    oracle = np.all((lo[:, None] <= points) & (points <= hi[:, None]), axis=2).sum(axis=1)
    count = bind_region(index.spec, mode="count")
    any_query = bind_region(index.spec)
    limited = bind_region(index.spec, mode="count", count_limit=2)
    for query, expected in ((count, oracle), (any_query, oracle > 0),
                            (limited, np.minimum(oracle, 2))):
        result, status = jax.jit(query)(index.data, lo, hi)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(status, 1)
    empty = bvh.build(primitive, primitive.data(np.empty((0, 3), np.float32)))
    result, status = count(empty.data, lo[:1], hi[:1])
    np.testing.assert_array_equal(result, 0)
    np.testing.assert_array_equal(status, 1)
    bad_lo = np.array([[np.nan, 0, 0], [2, 0, 0]], np.float32)
    bad_hi = np.array([[1, 1, 1], [1, 1, 1]], np.float32)
    _, status = count(index.data, bad_lo, bad_hi)
    np.testing.assert_array_equal(status, -1)
    with pytest.raises(ValueError, match="count_limit"):
        bind_region(index.spec, mode="count", count_limit=0)


def test_point2_closed_box_contact():
    primitive = Points2()
    index = bvh.build(primitive, primitive.data(np.array([[0, 0], [1, 1]], np.float32)))
    q = bind_region(index.spec, mode="count")
    result, status = q(index.data,
                       np.array([[0, 0], [.25, .25]], np.float32),
                       np.array([[0, 0], [.75, .75]], np.float32))
    np.testing.assert_array_equal(result, [1, 0])
    np.testing.assert_array_equal(status, 1)


def test_segment_exact_contacts_degenerate_and_scales():
    for scale in (1e-5, 1.0, 1e5):
        primitive = Segments2()
        a = np.array([[-1, 1], [0, 0], [3, 3]], np.float32) * scale
        b = np.array([[1, -1], [0, 0], [3, 3]], np.float32) * scale
        index = bvh.build(primitive, primitive.data(a, b))
        q = bind_region(index.spec, mode="count")
        lo = np.array([[0, 0], [.5, .5], [3, 3]], np.float32) * scale
        hi = np.array([[0, 0], [.6, .6], [3, 3]], np.float32) * scale
        result, status = q(index.data, lo, hi)
        np.testing.assert_array_equal(result, [2, 0, 1])
        np.testing.assert_array_equal(status, 1)


def test_segment3_closed_faces_and_bbox_false_positive():
    primitive = Segments3()
    a = np.array([[-1, 1, 1], [0, 0, 0]], np.float32)
    b = np.array([[1, -1, -1], [0, 0, 0]], np.float32)
    index = bvh.build(primitive, primitive.data(a, b))
    q = bind_region(index.spec, mode="count")
    lo = np.array([[0, 0, 0], [.5, .5, .5], [0, 0, 0]], np.float32)
    hi = np.array([[0, 0, 0], [.6, .6, .6], [0, 0, 0]], np.float32)
    result, status = q(index.data, lo, hi)
    np.testing.assert_array_equal(result, [2, 0, 2])
    np.testing.assert_array_equal(status, 1)


@pytest.mark.parametrize("primitive,make_source,witness", [
    (Segments2(), lambda p: p.data([[0, 0]], [[1, 1]]), [1, 1]),
    (Segments3(), lambda p: p.data([[0, 0, 0]], [[1, 1, 1]]), [1, 1, 1]),
    (Discs2(), lambda p: p.data([[1, 1]], [0.0]), [1, 1]),
    (Triangles3(), lambda p: p.indexed([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]),
     [1, 0, 0]),
    (PlanarQuads3(), lambda p: p.indexed([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                                        [[0, 1, 2, 3]]), [0, 1, 0]),
])
@pytest.mark.parametrize("query_kind", ["any", "count", "overlap"])
def test_witness_and_invalid_boxes_on_device(primitive, make_source, witness, query_kind):
    index = bvh.build(primitive, make_source(primitive))
    is_overlap = query_kind == "overlap"
    query = bind_overlap(index.spec) if is_overlap else bind_region(index.spec, mode=query_kind)
    witness = np.asarray(witness, dtype=np.float32)
    nan_lower = witness.copy()
    nan_lower[0] = np.nan
    inf_upper = witness.copy()
    inf_upper[0] = np.inf
    lower = np.stack((witness, witness + 2, nan_lower, witness + 1, witness))
    upper = np.stack((witness, witness + 2, witness, witness, inf_upper))
    expected = ([1, 0, 0, 0, 0], [1, 0 if is_overlap else 1, -1, -1, -1])
    for result, want in zip(query(index.data, lower, upper), expected, strict=True):
        np.testing.assert_array_equal(result, want)

    Vec, Geometry = primitive.space.point_type, primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry,
                 lo: wp.array(dtype=Vec), hi: wp.array(dtype=Vec),
                 values: wp.array(dtype=int), statuses: wp.array(dtype=int)):
        i = wp.tid()
        value, status = wp.static(query.device)(lo[i], hi[i], tree, geometry)
        values[i] = value
        statuses[i] = status

    device = wp.device_from_jax(jax.devices()[0])
    tree, geometry = index.data
    inputs = [device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device),
              wp.array(lower, dtype=Vec, device=device), wp.array(upper, dtype=Vec, device=device)]
    results = run_kernel(evaluate, len(lower), inputs, [(len(lower), int)] * 2,
                         queries=(query,), device=device)
    for result, want in zip(results, expected, strict=True):
        np.testing.assert_array_equal(result, want)


@pytest.mark.parametrize("capacity", [1, STACK_CAPACITY])
def test_box_walk_restores_deferred_sibling_and_propagates_exhaustion(capacity):
    primitive = Segments2()
    spec = bvh.IndexSpec(primitive)
    source = primitive.indexed(
        [[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1]],
        [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]],
    )
    # The left subtree contains the horizontal edges. Both leaf bounds meet
    # the query, but neither leaf contains a hit. The vertical edges lie in
    # the right leaf, which the root defers before descending.
    payload = bvh.BVHPayload(
        np.array([[0, 0, 0]] * 4 + [[1, 0, 0]], dtype=np.float32),
        np.array([[2, 1, 0]] * 3 + [[1, 1, 0], [2, 1, 0]], dtype=np.float32),
        np.array([1, 3, -1, -1, -1], dtype=np.int32),
        np.array([2, 4, -1, -1, -1], dtype=np.int32),
        np.array([0, 0, 4, 0, 2], dtype=np.int32),
        np.array([0, 0, 2, 2, 2], dtype=np.int32),
        np.array([0, 4, 1, 3, 2, 5], dtype=np.int32),
        np.array(0, dtype=np.int32),
    )
    lo, hi = map(primitive.space.embed_points_np, primitive.bounds(source))
    index = bvh.Index(spec, bvh.IndexData(*pack_built_tree(spec, source, payload, lo, hi)))
    boundary = prepare_boundary(index, source, silhouettes=False)
    any_query = bind_region(spec, stack_capacity=capacity)
    count_query = bind_region(spec, mode="count", stack_capacity=capacity)
    overlap_query = bind_overlap(spec, stack_capacity=capacity)
    box_query = bind_region_classify(spec, stack_capacity=capacity)
    lower = np.array([-.25, .5], dtype=np.float32)
    upper = np.array([2.25, .5], dtype=np.float32)
    expected = [(0, -1)] * 4 if capacity == 1 else [(1, 1), (2, 1), (1, 1), (0, 1)]
    queries = any_query, count_query, overlap_query, box_query
    for query, want in zip(queries, expected, strict=True):
        data = boundary if query is box_query else index.data
        np.testing.assert_array_equal(jax.jit(query)(data, lower, upper), want)

    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry, core: BoundaryCore,
                 lower: wp.vec2, upper: wp.vec2, output: wp.array2d(dtype=int)):
        hit, hit_status = wp.static(any_query.device)(lower, upper, tree, geometry)
        count, count_status = wp.static(count_query.device)(lower, upper, tree, geometry)
        overlap, overlap_status = wp.static(overlap_query.device)(lower, upper, tree, geometry)
        label, box_status = wp.static(box_query.device)(lower, upper, tree, geometry, core)
        output[0, 0] = hit
        output[0, 1] = hit_status
        output[1, 0] = count
        output[1, 1] = count_status
        output[2, 0] = overlap
        output[2, 1] = overlap_status
        output[3, 0] = label
        output[3, 1] = box_status

    device = wp.device_from_jax(jax.devices()[0])
    tree, geometry = index.data
    payloads = [(DeviceTree, tree), (Geometry, geometry), (BoundaryCore, boundary.core)]
    args = [device_payload(kind, value, device) for kind, value in payloads]
    args.extend((wp.vec2(*lower), wp.vec2(*upper)))
    result, = run_kernel(evaluate, 1, args, [((4, 2), int)], queries=queries, device=device)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("primitive,vertices", [
    (Triangles3(), [[0, 0, 0], [2, 0, 0], [0, 2, 0]]),
    (PlanarQuads3(), [[0, 0, 0], [2, 0, 0], [1.5, .75, 0], [0, 2, 0]]),
])
def test_polygon_exact_closed_box_contacts(primitive, vertices):
    index = bvh.build(primitive, primitive.indexed(vertices, [list(range(len(vertices)))]))
    lo = np.array([[1.5, 1.5, -.1], [.2, .2, 0], [2, 0, 0],
                   [0, 0, .1], [-.1, -.1, -.1], [.5, -.1, -.1]], np.float32)
    hi = np.array([[1.6, 1.6, .1], [.3, .3, 0], [2.1, .1, .1],
                   [2, 2, .2], [.1, .1, .1], [1.5, 0, .1]], np.float32)
    for mode in ("any", "count"):
        query = bind_region(index.spec, primitive.region.specialize(FP32), mode=mode)
        result, status = jax.jit(query)(index.data, lo, hi)
        np.testing.assert_array_equal(result, [0, 1, 1, 0, 1, 1])
        np.testing.assert_array_equal(status, 1)


def test_degenerate_triangle_closed_box_contacts():
    primitive = Triangles3()
    vertices = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0]], np.float32)
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    # The first point equals a packed vertex. The second lies between vertices.
    points = np.array([[1, 0, 0], [.5, 0, 0], [.5, .1, 0]], np.float32)
    result, status = bind_region(index.spec)(index.data, points, points)
    np.testing.assert_array_equal(result, [1, 1, 0])
    np.testing.assert_array_equal(status, 1)


@pytest.mark.parametrize("far,near", [(3., -.1), (1.e8, 1.)])
def test_indexed_triangle_contact_at_original_vertices(far, near):
    from sengi.bvh import Config

    primitive = Triangles3()
    offsets = np.array([30., -20., 50., -40., 0., 20.], np.float32)
    facets = np.tile(np.array([[far, 0, 0], [near, 1, 0], [near, 0, 1]], np.float32),
                     (len(offsets), 1, 1))
    facets[:, :, 1] += offsets[:, None]
    indices = np.arange(3 * len(facets)).reshape(-1, 3)
    index = bvh.build(primitive, primitive.indexed(facets.reshape(-1, 3), indices),
                                config=Config(leaf_size_threshold=1))
    tree, geometry = index.data
    assert not np.array_equal(tree.prim_ids, np.arange(len(facets)))

    vertices = facets.reshape(-1, 3)
    expected_ids = np.repeat(np.arange(len(facets)), 3)

    def run(query, *args):
        return jax.jit(query)(index.data, *args)

    # Reconstructing the second vertex from rounded edges can move it off the face.
    reconstructed = facets[:, 0] + (facets[:, 1] - facets[:, 0])
    boxes = np.concatenate((vertices, reconstructed))
    for mode in ("any", "count"):
        for arithmetic in (FP32, CFP32):
            hit, status = run(bind_region(index.spec, mode=mode, arithmetic=arithmetic), boxes, boxes)
            np.testing.assert_array_equal(hit[:len(vertices)], 1)
            np.testing.assert_array_equal(status, 1)
            if arithmetic is CFP32:
                np.testing.assert_array_equal(hit[len(vertices):], 0)
    hit, _ = run(bind_overlap(index.spec), vertices, vertices)
    np.testing.assert_array_equal(hit, True)

    metric = Euclidean()
    point, distance, ids, _ = run(bind_nearest(index.spec, metric), vertices, 0.)
    np.testing.assert_array_equal(point, vertices)
    np.testing.assert_array_equal(distance, 0.)
    np.testing.assert_array_equal(ids, expected_ids)
    _, points, count, _ = run(bind_knn(index.spec, 2, metric, return_points=True), vertices, 0.)
    np.testing.assert_array_equal(points[:, 0], vertices)
    np.testing.assert_array_equal(count, 1)
    count, _ = run(bind_radius(index.spec, metric, mode="count"), vertices, 0.)
    np.testing.assert_array_equal(count, 1)

    midpoints = (facets[:, 1] + facets[:, 2]) * .5
    direction = np.broadcast_to(np.array([1., 0., 0.], np.float32), midpoints.shape)
    times, ids, hit, _ = run(bind_rays(index.spec), midpoints - direction, direction, 2.)
    np.testing.assert_array_equal(hit, True)
    np.testing.assert_array_equal(times, 1.)
    np.testing.assert_array_equal(ids, np.arange(len(facets)))


def test_indexed_triangle_closest_points_on_edge_and_interior():
    primitive = Triangles3()
    vertices = np.array([[1.e8, 0, 0], [1, 1, 0], [1, -1, 0]], np.float32)
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    points = np.array([[0, .25, 0], [1.5, .5, 2], [0, 0, 0]], np.float32)
    expected = np.array([[1, .25, 0], [1.5, .5, 0], [1, 0, 0]], np.float32)
    nearest, distances, _, _ = jax.jit(bind_nearest(index.spec, Euclidean()))(index.data, points)
    np.testing.assert_array_equal(nearest, expected)
    np.testing.assert_array_equal(distances, [1., 2., 1.])

    # The rounded-edge representation used to extend the face down to x=0.
    overlap, _ = jax.jit(bind_overlap(index.spec))(index.data, points[2:], points[2:])
    np.testing.assert_array_equal(overlap, False)


def test_external_region_callback_compiles_with_geometry_and_slot():
    from tests.typing.warp_api.real_extension import ExternalArrays, ExternalPoints
    from tests.typing.warp_api.region_valid import external

    primitive = ExternalPoints()
    index = bvh.build(primitive, ExternalArrays(jnp.array([[0., 0., 0.], [1., 1., 1.]])))
    result, status = jax.jit(external)(index.data, [[0., 0., 0.]], [[0., 0., 0.]])
    np.testing.assert_array_equal(result, [1])
    np.testing.assert_array_equal(status, 1)


@pytest.mark.parametrize("scale,shift", [(1e-12, 0.0), (1e-5, 0.0), (1.0, 0.0), (1e5, 1e6), (1e12, 0.0)])
def test_triangle_scaled_boxes(scale, shift):
    primitive = Triangles3()
    vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], np.float32) * scale + shift
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    q = bind_region(index.spec)
    lo = np.array([[.2, .2, -.1], [1.5, 1.5, -.1]], np.float32) * scale + shift
    hi = np.array([[.3, .3, .1], [1.6, 1.6, .1]], np.float32) * scale + shift
    result, status = q(index.data, lo, hi)
    np.testing.assert_array_equal(result, [True, False])
    np.testing.assert_array_equal(status, 1)


def test_closed_surface_inside_outside_intersects():
    primitive = Triangles3()
    mesh = trimesh.creation.box(extents=(2, 2, 2))
    source = primitive.indexed(mesh.vertices, mesh.faces)
    index = bvh.build(primitive, source)
    boundary = prepare_boundary(index, source, silhouettes=False)
    q = bind_region_classify(index.spec,
                             metadata_host_type=type(boundary.core))
    lo = np.array([[0, 0, 0], [2, 2, 2], [.9, 0, 0], [1, 0, 0], [1, 1, 1]], np.float32)
    hi = np.array([[.1, .1, .1], [2.1, 2.1, 2.1], [1.1, .1, .1], [1, 0, 0], [1.1, 1.1, 1.1]], np.float32)
    result, status = jax.jit(q)(boundary, lo, hi)
    np.testing.assert_array_equal(result, [1, -1, 0, 0, 0])
    np.testing.assert_array_equal(status, 1)
    # Intersecting boxes must also reject metadata for an open surface.
    invalid_core = boundary.core._replace(closed=jnp.array([0], jnp.int32))
    invalid_result, invalid_status = q(replace(boundary, core=invalid_core), lo, hi)
    np.testing.assert_array_equal(invalid_status, -1)
    np.testing.assert_array_equal(invalid_result, 0)
    assert bind_region_classify(bvh.IndexSpec(primitive),
                               metadata_host_type=type(boundary.core)) is q
    with pytest.raises(TypeError, match="boundary core.*BoundaryCoreData"):
        q(replace(boundary, core=boundary.core._asdict()), lo, hi)


@wp.func
def _custom_point(data: PointsData3, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
    point = data.a[slot]
    return (lo[0] <= point[0] <= hi[0] and lo[1] <= point[1] <= hi[1] and
            lo[2] <= point[2] <= hi[2] and point[1] == 0.0)


def test_custom_callback_fused_into_one_warp_kernel():
    primitive = Points3()
    tree, geometry = bvh.build(primitive, primitive.data(np.array([[0, 0, 0], [0, 1, 0]], np.float32))).data
    query = bind_region(bvh.IndexSpec(primitive), RegionIntersectionPolicy(_custom_point), mode="count")
    fn = query.device
    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(t: DeviceTree, g: Geometry, result: wp.array(dtype=wp.int32)):
        count, status = wp.static(fn)(wp.vec3(-1, -1, -1), wp.vec3(1, 1, 1), t, g)
        result[0] = count if status == 1 else -1

    device = wp.device_from_jax(jax.devices()[0])
    (output,) = run_kernel(
        kernel, 1, [device_payload(DeviceTree, tree, device),
                    device_payload(Geometry, geometry, device)],
        [((1,), wp.int32)], queries=(query,), device=device,
    )
    np.testing.assert_array_equal(output, [1])
