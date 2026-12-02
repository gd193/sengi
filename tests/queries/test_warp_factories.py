"""Factory specialization against independent geometry and metric oracles."""
from sengi import bvh
from sengi.queries.domain import SingleRayOps
from collections import namedtuple
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi.metrics.nearest import projected_euclidean, slot_evaluator, point_finalizer, ItemCull, NodeRefinement
from sengi.geometry.space import Space2, Space3
from sengi.warp.contracts import Ray, warp_struct  # noqa: E402
from sengi.bvh import Config  # noqa: E402

from sengi.metrics.nearest import Angular, Euclidean, Silhouette
from sengi.primitives.points import Points2, Points3
from sengi.primitives.segments import Segments2, Segments3
from sengi.primitives.silhouette_edges import SilhouetteEdges3
from sengi.primitives.triangles import Triangles3
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.rays import bind as bind_rays
from tests.support.warp_callbacks import Balls, BallArrays, ball_evaluate, ball_lower_bound, weighted_callbacks


@pytest.mark.parametrize(("field", "shape", "jit"), [
    ("packed_nodes", (1, 3, 4), False),
    ("packed_nodes", (1, 1, 4), True),
    ("node_leaf_count", (2,), True),
    ("node_upper", (2, 3), True),
    ("prim_ids", (1, 1), True),
])
def test_nearest_rejects_malformed_tree_extents(field, shape, jit):
    primitive = Points3()
    built = bvh.build(primitive, primitive.data([[0., 0., 0.]]))
    tree, geometry = built.data
    malformed = replace(tree, **{field: jnp.zeros(shape, dtype=getattr(tree, field).dtype)})
    query = bind_nearest(built.spec, packed_nodes=True)
    call = jax.jit(query) if jit else query
    with pytest.raises(ValueError, match=field + " must have shape"):
        call((malformed, geometry), jnp.zeros(3))


@dataclass(frozen=True)
class WeightedMetric:
    native: None = field(default=None, init=False)
    weights: tuple = (1., 25., .2)

    def bind(self, primitive):
        weights = wp.vec3(*self.weights)

        @wp.func
        def bound(q: wp.vec3, lo: wp.vec3, hi: wp.vec3):
            delta = wp.max(wp.max(lo-q, wp.vec3(0.0)), q-hi)
            return wp.dot(wp.cw_mul(delta, delta), wp.static(weights))

        @wp.func
        def evaluate_item(q: wp.vec3, item: Any, limit: float):
            delta = q-item.a
            return item.a, wp.dot(wp.cw_mul(delta, delta), wp.static(weights))

        return replace(Euclidean().bind(primitive), node_bound=bound, evaluate_item=evaluate_item,
                       evaluate=slot_evaluator(wp.vec3, primitive.data_type, primitive.load, evaluate_item))


def test_warp_factory_custom_metric_and_static_isolation():
    primitive = Points3()
    rng = np.random.default_rng(81)
    data = primitive.data(rng.normal(size=(101, 3)))
    index = bvh.build(primitive, data)
    queries = rng.normal(size=(47, 3)).astype(np.float32)
    variants = [(Euclidean(), (1, 1, 1)), (WeightedMetric(), (1, 25, .2)),
                (WeightedMetric((9, .1, 3)), (9, .1, 3))]
    for metric, weights in variants+variants[::-1]:
        got = jax.jit(bind_nearest(index.spec, metric))(index.data, queries)
        d2 = np.sum((queries[:, None]-np.asarray(data.a)[None])**2*np.array(weights), axis=-1)
        np.testing.assert_array_equal(got[2], d2.argmin(axis=1))
        np.testing.assert_allclose(got[1], np.sqrt(d2.min(axis=1)), rtol=3e-6)


def test_warp_factory_batching_dynamic_data_and_cpu():
    primitive = Segments2()
    tree, geometry = bvh.build(primitive, primitive.data([[0., 0]], [[2., 0]])).data
    nearest = bind_nearest(bvh.IndexSpec(primitive), Euclidean())
    q = jnp.array([[[1., 1], [3., 0]], [[-1., 0], [0., 2]]])
    batch = jax.jit(jax.vmap(jax.vmap(nearest, in_axes=(None, 0)), in_axes=(None, 0)))
    expected = batch(bvh.IndexData(tree, geometry), q)
    np.testing.assert_allclose(expected[1], [[1, 1], [1, 2]])
    cpu = jax.devices("cpu")[0]
    on_cpu = batch(*(jax.device_put(v, cpu) for v in (bvh.IndexData(tree, geometry), q)))
    for a, b in zip(expected, on_cpu, strict=True):
        np.testing.assert_array_equal(a, b)
    changed = geometry._replace(a=geometry.a+jnp.array([0., 1]), b=geometry.b+jnp.array([0., 1]))
    shifted_tree = replace(
        tree,
        packed_nodes=tree.packed_nodes.at[..., :3].add(jnp.array([0., 1, 0])),
        node_lower=tree.node_lower+jnp.array([0., 1, 0]),
                                 node_upper=tree.node_upper+jnp.array([0., 1, 0]))
    np.testing.assert_allclose(batch(bvh.IndexData(shifted_tree, changed), q)[1], [[0, np.sqrt(2)], [np.sqrt(2), 1]])
    assert nearest(bvh.IndexData(tree, geometry), jnp.empty((2, 0, 2)))[0].shape == (2, 0, 2)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("cache_bounds", [False, True])
def test_warp_factory_caps_ties_empty_and_invalid(dimension, cache_bounds):
    primitive = (Points2() if dimension == 2 else Points3())
    points = np.zeros((2, dimension), np.float32)
    points[:, 0] = [-1., 1.]
    index = bvh.build(primitive, primitive.data(points), config=Config(leaf_size_threshold=1))
    nearest = bind_nearest(index.spec, Euclidean(), cache_bounds=cache_bounds)
    queries = jnp.zeros((7, dimension)).at[4, 0].set(jnp.nan)
    caps = jnp.array([0., .5, 1., jnp.inf, 1., -1., jnp.nan])
    point, distance, ids, status = jax.jit(nearest)(index.data, queries, caps)
    np.testing.assert_array_equal(status, [0, 0, 1, 1, -1, -1, -1])
    assert np.isin(ids[2:4], [0, 1]).all()
    np.testing.assert_array_equal(ids[status != 1], -1)
    np.testing.assert_array_equal(point[2:4], points[np.asarray(ids[2:4])])
    np.testing.assert_allclose(distance[2:4], 1.)
    built_index = bvh.build(primitive, primitive.data(np.empty((0, dimension))))
    assert int(nearest(built_index.data, jnp.zeros(dimension))[3]) == 0
    with pytest.raises(ValueError, match="trailing shape"):
        nearest(index.data, jnp.zeros(dimension-1))
    with pytest.raises(TypeError, match="EndpointOps"):
        bind_nearest(bvh.IndexSpec(Triangles3()), Angular())


@warp_struct
class IndexedData:
    vertices: wp.array(dtype=wp.vec3)
    indices: wp.array(dtype=wp.int32)


@wp.func
def _indexed_load(data: Any, slot: int):
    return data.vertices[data.indices[slot]]


@wp.func
def _point_bounds(item: wp.vec3):
    return item, item


@wp.func
def _point_closest(query: wp.vec3, item: wp.vec3):
    return item


@dataclass(frozen=True)
class IndexedPoints:
    native: None = None
    space: Space3 = Space3()
    data_type: object = IndexedData
    load: object = _indexed_load
    bounds_of_item: object = _point_bounds
    item_type = wp.vec3

    @property
    def euclidean(self):
        return projected_euclidean(self.space, self.data_type, self.load, _point_closest)

    def bounds(self, data):
        points = np.asarray(data.vertices)[np.asarray(data.indices)]
        return points, points

    def pack(self, data, ids):
        return data._replace(indices=data.indices[ids])


def test_warp_factory_custom_indexed_primitive():
    Data = namedtuple("IndexedArrays", ["vertices", "indices"])
    primitive = IndexedPoints()
    data = Data(jnp.array([[0., 0, 0], [3., 0, 0], [1., 2, 0], [-1., 1, 0]]),
                jnp.array([3, 1, 0], jnp.int32))
    built_index = bvh.build(primitive, data)
    tree, geometry = built_index.data
    assert geometry.vertices is data.vertices
    point, distance, index, status = jax.jit(bind_nearest(built_index.spec, Euclidean()))(
        built_index.data, jnp.array([[.1, 0, 0], [-2., 1, 0], [4., 0, 0]]))
    np.testing.assert_array_equal(index, [2, 0, 1])
    np.testing.assert_allclose(distance, [.1, 1, 1])
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_array_equal(point, [[0, 0, 0], [-1, 1, 0], [3, 0, 0]])


@pytest.mark.parametrize("primitive_type,space_type", [
    (Points2, Space2), (Segments2, Space2), (Points3, Space3), (Segments3, Space3),
])
def test_angular_direction_in_translated_space_on_cuda(primitive_type, space_type):
    if not wp.is_cuda_available():
        pytest.skip("CUDA is required")

    Vec = space_type.point_type
    embed_point, project_point = space_type.embed_point, space_type.project_point
    ordinary = primitive_type()
    Item = ordinary.item_type
    bounds_of_item = ordinary.bounds_of_item

    @wp.func
    def embed(point: Vec):
        return embed_point(point) + wp.vec3(128.0, 0.0, 0.0)

    @wp.func
    def project(point: wp.vec3):
        return project_point(point - wp.vec3(128.0, 0.0, 0.0))

    @wp.func
    def bounds(item: Item):
        lo, hi = bounds_of_item(item)
        offset = wp.vec3(128.0, 0.0, 0.0)
        return lo + offset, hi + offset

    class TranslatedSpace(space_type):
        embed_point = embed
        project_point = project

        def embed_points_np(self, points):
            return super().embed_points_np(points) + np.array([128., 0., 0.], points.dtype)

    class TranslatedPrimitive(primitive_type):
        space = TranslatedSpace()
        bounds_of_item = bounds

    with jax.default_device(jax.devices("cuda")[0]):
        primitive = TranslatedPrimitive()
        targets = np.array([[0., 1., 0.], [0., -1., 0.]])[:, :space_type.dimension]
        data = primitive.data(targets) if primitive_type in (Points2, Points3) else primitive.data(targets, 2 * targets)
        index = bvh.build(primitive, data, config=Config(leaf_size_threshold=1))
        queries = jnp.array([[[0., 0., 0.], [0., 1., 0.]], [[0., 0., 0.], [1., 1., 0.]]])
        queries = queries[..., :space_type.dimension]
        point, angle, ids, status = bind_nearest(index.spec, Angular())(index.data, queries, 1.0)
    np.testing.assert_allclose(angle, [0., np.pi / 4], atol=1e-6)
    np.testing.assert_array_equal(ids, [0, 0])
    np.testing.assert_array_equal(status, [1, 1])
    np.testing.assert_allclose(point[:, 0], 0.)
    assert np.all((point[:, 1] >= 1.) & (point[:, 1] <= 2.))


@pytest.mark.parametrize("metric,queries", [
    (Euclidean(), jnp.zeros(3)),
    (Angular(), jnp.array([[0., 0, 0], [1., 0, 0]])),
])
def test_warp_factory_silhouette_eligibility(metric, queries):
    primitive = SilhouetteEdges3()
    data = primitive.data([[1., -1, 0], [2., -1, 0]], [[1., 1, 0], [2., 1, 0]],
                          [[-1., 0, 0], [0., 1, 0]], [[-1., 0, 0], [0., -1, 0]])
    index = bvh.build(primitive, data)
    nearest = bind_nearest(index.spec, metric, predicate=Silhouette())
    point, distance, edge, status = jax.jit(nearest)(index.data, queries)
    assert int(edge) == 1 and int(status) == 1
    np.testing.assert_allclose(point, [2, 0, 0], atol=1e-6)
    assert float(distance) == (2 if isinstance(metric, Euclidean) else 0)


@pytest.mark.parametrize("reverse", [False, True])
def test_segment_nearest_preserves_endpoint_and_nearby_interior(reverse):
    primitive = Segments3()
    endpoints = [[[-2**25, 0, 0]], [[1, 0, 0]]]
    if reverse:
        endpoints.reverse()
    index = bvh.build(primitive, primitive.data(*endpoints))
    x = jnp.array([[1., 0, 0], [.5, 0, 0]], jnp.float32)
    point, distance, _, status = bind_nearest(index.spec)(index.data, x, 0.)
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_array_equal(distance, 0.)
    np.testing.assert_array_equal(point, x)


def test_segment_nearest_far_perpendicular_query():
    primitive = Segments3()
    a, b = [[-65., 64., 0.]], [[-64., 65., 0.]]
    for start, end in ((a, b), (b, a)):
        index = bvh.build(primitive, primitive.data(start, end))
        point, _, _, status = bind_nearest(index.spec)(index.data, jnp.array([2**30, -2**30, 0.], jnp.float32))
        assert int(status) == 1
        np.testing.assert_array_equal(point, [-64.5, 64.5, 0.])


def _square_segments():
    primitive = Segments2()
    a = jnp.array([[-1., -1], [1., -1], [1., 1], [-1., 1]])
    return bvh.build(primitive, primitive.data(a, jnp.roll(a, -1, axis=0)))


def test_warp_factory_segment_rays_ownership_bounds_and_overflow():
    index = _square_segments()
    origin, direction = jnp.zeros(2), jnp.array([1., 0])
    count = bind_rays(index.spec, "count")
    for d in (direction, -direction, jnp.array([1., 1]), jnp.array([-1., -1])):
        np.testing.assert_array_equal(count(index.data, origin, d), [1, 1])
        np.testing.assert_array_equal(count(index.data, origin, d, min_t=-jnp.inf), [2, 1])
    all_hits = bind_rays(index.spec, "all")
    times, faces, total, status = all_hits(index.data, origin, direction, min_t=-jnp.inf, max_hits=1)
    assert int(total) == 2 and int(status) == -2
    assert np.isfinite(times).all() and np.all(np.asarray(faces) >= 0)
    times, _, total, status = all_hits(index.data, origin, direction, min_t=-jnp.inf, max_hits=2)
    np.testing.assert_array_equal(np.sort(times), [-1, 1])
    assert int(total) == 2 and int(status) == 1
    np.testing.assert_array_equal(count(index.data, origin, direction, 1., min_t=1.), [1, 1])
    first = bind_rays(index.spec, "first", exclude=True)
    t, face, hit, status = first(index.data, origin, direction)
    assert float(t) == 1 and bool(hit) and int(status) == 1
    assert not bool(first(index.data, origin, direction, exclude_face=face)[2])
    np.testing.assert_array_equal(count(index.data, origin, direction, exclude_face=face), [0, 0])
    for d in (jnp.zeros(2), jnp.array([jnp.nan, 0])):
        result = all_hits(index.data, origin, d, max_hits=2)
        np.testing.assert_array_equal(result[2:], -1)
        assert np.isposinf(result[0]).all() and np.all(np.asarray(result[1]) == -1)


def test_warp_factory_ray_batching_and_cpu():
    index = _square_segments()
    all_hits = bind_rays(index.spec, "all")
    def query(index_data, o, d):
        return all_hits(index_data, o, d, max_hits=4)
    run = jax.jit(jax.vmap(jax.vmap(query, in_axes=(None, 0, 0)),
                            in_axes=(None, 0, 0)))
    origins = jnp.array([[[0., 0], [-2., 0]], [[2., 0], [0., .2]]])
    directions = jnp.broadcast_to(jnp.array([1., 0]), origins.shape)
    result = run(index.data, origins, directions)
    np.testing.assert_array_equal(result[2], [[1, 2], [0, 1]])
    cpu = jax.devices("cpu")[0]
    expected = run(*(jax.device_put(v, cpu) for v in (index.data, origins, directions)))
    for a, b in zip(result, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def _assert_ray_hit(mode, result, expected):
    np.testing.assert_array_equal(result[-1], expected)
    np.testing.assert_array_equal(result[2] if mode in ("first", "all") else result[0], expected)


@pytest.mark.parametrize("mode", ["first", "any", "count", "all"])
def test_segment_ray_interval_endpoints(mode):
    primitive = Segments2()
    vertices = np.array([[-1., -1], [1., -1], [1., 1], [-1., 1]], np.float32)
    base = np.array([[1., 0], [1., 1e-30], [.75, 1.], [1., 1.]], np.float32)
    directions = np.concatenate([base*s for s in (2.**-30, 1., 2.**30, -1.)])
    times = 1/np.max(np.abs(directions), axis=1)
    previous, following = np.nextafter(times, -np.inf), np.nextafter(times, np.inf)
    maximum = np.column_stack((previous, times, following, np.full_like(times, np.inf))).ravel()
    minimum = np.column_stack((np.zeros((len(times), 3)), following)).astype(np.float32).ravel()
    directions = np.repeat(directions, 4, axis=0)
    expected = np.tile([False, True, True, False], len(times))
    query = jax.jit(bind_rays(bvh.IndexSpec(primitive), mode), static_argnames=("max_hits",))
    for reverse in (False, True):
        a, b = vertices, np.roll(vertices, -1, axis=0)
        index = bvh.build(primitive, primitive.data(b, a) if reverse else primitive.data(a, b),
                          config=Config(leaf_size_threshold=1))
        result = query(index.data, np.zeros_like(directions), directions, maximum,
                       min_t=minimum, **({"max_hits": 2} if mode == "all" else {}))
        _assert_ray_hit(mode, result, expected)
        if mode in ("first", "all"):
            returned = np.asarray(result[0])[:, 0] if mode == "all" else np.asarray(result[0])
            np.testing.assert_array_equal(returned[expected], np.repeat(times, 4)[expected])


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("mode", ["first", "any", "count", "all"])
def test_ray_narrow_leaf_roundoff(mode, dimension):
    vertices = np.array([[0xbf2948b8, 0x3f4009f0], [0xbf296e69, 0x3f3fe8af],
                         [0xbf299415, 0x3f3fc767]], np.uint32).view(np.float32)
    origin, direction = np.array([[3193768802, 1019335998], [3204854055, 1062863525]],
                                 np.uint32).view(np.float32)
    primitive = Segments2() if dimension == 2 else Triangles3()
    a, b = np.vstack((vertices[:2], [10., 10.])), np.vstack((vertices[1:], [11., 11.]))
    if dimension == 2:
        raw = primitive.data(a, b)
    else:
        a, b = (np.pad(v, ((0, 0), (0, 1))) for v in (a, b))
        c = b+np.array([0., 0., 1.], np.float32)
        raw = primitive.indexed(np.stack((b, c, a), axis=1).reshape(-1, 3), np.arange(9).reshape(3, 3))
        origin, direction = np.append(origin, np.float32(.25)), np.append(direction, np.float32(.125))
    index = bvh.build(primitive, raw, config=Config(leaf_size_threshold=2))
    tree, data = index.data
    # The third primitive forces a child test whose unpadded slabs invert by one ULP.
    assert np.any(np.asarray(tree.node_leaf_count) == 2)
    result = jax.jit(bind_rays(index.spec, mode), static_argnames=("max_hits",))(
        index.data, origin, direction, 10., **({"max_hits": 1} if mode == "all" else {}))
    _assert_ray_hit(mode, result, 1)
    if mode in ("first", "all"):
        assert np.asarray(result[1]).reshape(-1)[0] == 1
        expected = np.float32(0.8518937471553134)
        np.testing.assert_array_equal(np.asarray(result[0]).reshape(-1)[0], expected)


@pytest.mark.parametrize("scale", [2.**-120, 2.**-100, 1., 2.**100])
@pytest.mark.parametrize("translated", [False, True])
def test_segment_ray_filtered_endpoint_neighbours(scale, translated):
    primitive = Segments2()
    shift = 2.**20*scale if translated else 0.
    slope = np.float32(2.**-20)
    index = bvh.build(primitive, primitive.data(
        [[shift+scale, -scale*slope]], [[shift+scale, scale*slope]]))
    directions = np.column_stack((np.ones(3, np.float32),
        [np.nextafter(slope, np.float32(0)), slope,
         np.nextafter(slope, np.float32(np.inf))]))
    # The CPU's existing DAZ conversion loses subnormal endpoint components.
    expected = ([False, False, False] if scale == 2.**-120
                and jax.devices()[0].platform == "cpu" else [True, True, False])
    for mode in ("first", "any"):
        result = jax.jit(bind_rays(index.spec, mode))(
            index.data, np.tile(np.array([shift, 0], np.float32), (3, 1)), directions, np.float32(2*scale))
        _assert_ray_hit(mode, result, expected)
        if mode == "first":
            np.testing.assert_array_equal(np.asarray(result[0])[expected], np.float32(scale))


@pytest.mark.parametrize("bits,exponent,expected", [
    # Opposite endpoint signs, with the crossing close to the high endpoint.
    ([0x31699a4a, 0xb5dcb961, 0x008d716b, 0x5b62ba12,
      0x969072b0, 0xf7860f0b, 0x049ffe95, 0x658ee884], 33, True),
    # Both endpoint signs are positive. At the second endpoint the term
    # -(b_y - origin_y) * direction_x dominates the negative x term.
    ([0xef963dbe, 0x2338f59b, 0x259bfad0, 0x9cd1c63a,
      0x98d4b857, 0x18dc93ad, 0x5f1731bd, 0xc6d22ad4], 0, False),
])
def test_segment_ray_unbalanced_endpoint_signs(bits, exponent, expected):
    a, b, origin, direction = np.array(bits, np.uint32).view(np.float32).reshape(4, 2)
    direction = np.ldexp(direction, exponent)
    primitive = Segments2()
    index = bvh.build(primitive, primitive.data(a[None], b[None]))
    for mode in ("first", "any", "count", "all"):
        result = jax.jit(bind_rays(index.spec, mode), static_argnames=("max_hits",))(
            index.data, origin, direction, 10., **({"max_hits": 1} if mode == "all" else {}))
        _assert_ray_hit(mode, result, expected)


@pytest.mark.parametrize("mode", ["first", "all"])
def test_segment_ray_axis_time_rounding(mode):
    primitive = Segments2()
    query = jax.jit(bind_rays(bvh.IndexSpec(primitive), mode), static_argnames=("max_hits",))
    cases = [
        ((0x3f9e402e, 0x32dea7f8, 0x3f57f6f4), 0., 0x3fbb964a),
        ((0x3f9e402e, 0x32dea7f8, 0x3f57f6f4), 2.**-25, 0x3fbb964a),
        ((0x3f800000, 0x00000000, 0x3f15ca56), 0., 0x3fdac251),
        ((0x3f800000, 0xb3800000, 0x3f15ca56), 0., 0x3fdac252),
    ]
    # The exact time is (coordinate - offset) / speed independent of
    # edge length. The first pair rounds down at the same midpoint.
    for bits, extra, expected in cases:
        coordinate, offset, speed = np.array(bits, np.uint32).view(np.float32)
        a = np.array([[coordinate, -extra], [-extra, coordinate]], np.float32)
        b = np.array([[coordinate, 1.], [1., coordinate]], np.float32)
        origins = np.array([[offset, .5], [.5, offset]], np.float32)
        directions = np.array([[speed, 0.], [0., speed]], np.float32)
        index = bvh.build(primitive, primitive.data(a, b))
        result = query(index.data, origins, directions, **({"max_hits": 1} if mode == "all" else {}))
        _assert_ray_hit(mode, result, 1)
        np.testing.assert_array_equal(np.asarray(result[0]).view(np.uint32), expected)


@pytest.mark.parametrize("transpose", [False, True])
def test_segment_ray_time_near_parallel(transpose):
    # The near endpoint is (3 / 2**32) * direction, and the origin is
    # -direction. The far endpoint differs from that line by a nonzero
    # determinant of magnitude 1, so the exact crossing time is
    # 1 + 3 / 2**32. Transposing changes the half-open owner.
    n = 2**22
    direction = np.array([n, n - 1], np.float32)
    near = np.ldexp(3 * direction, -32)
    far = np.array([n + 1, n], np.float32)
    if transpose:
        direction, near, far = direction[::-1], near[::-1], far[::-1]
    primitive = Segments2()
    accel = bvh.build(primitive, primitive.data([far], [near]))
    hi = np.array([1., np.nextafter(np.float32(1), np.float32(np.inf)), np.inf, np.inf], np.float32)
    excluded = np.array([-1, -1, -1, 0], np.int32)
    origin = np.tile(-direction, (len(hi), 1))
    directions = np.tile(direction, (len(hi), 1))
    for mode in ("first", "any", "count", "all"):
        query = bind_rays(accel.spec, mode, exclude=True)
        kwargs = {"max_hits": 1} if mode == "all" else {}
        result = query(accel.data, origin, directions, hi, exclude_face=excluded, **kwargs)
        owned = transpose or mode in ("first", "any")
        status = np.array([0, owned, owned, 0], np.int32)
        np.testing.assert_array_equal(result[-1], status)
        if mode in ("first", "all"):
            times, ids, count, _ = result
            np.testing.assert_array_equal(count, status)
            np.testing.assert_array_equal(np.asarray(ids).ravel(), np.where(status, 0, -1))
            missed = hi if mode == "first" else np.inf
            np.testing.assert_array_equal(np.asarray(times).ravel(), np.where(status, 1., missed))
        else:
            np.testing.assert_array_equal(result[0], status)


def test_warp_factory_custom_ray_callback():
    primitive = Segments2()
    original = primitive.ray.intersect

    @wp.func
    def intersect(ray: Ray, minimum: float, maximum: float,
                  data: Any, slot: int, half_open: bool, store_times: bool):
        if data.a[slot][0] == 2.0:
            return wp.vec2(0.0)
        return wp.static(original)(ray, minimum, maximum, data, slot, half_open, store_times)

    geometry = primitive.data([[1., -1], [2., -1], [3., -1]], [[1., 1], [2., 1], [3., 1]])
    index = bvh.build(primitive, geometry)
    result = bind_rays(index.spec, "all", ops=SingleRayOps(intersect))(index.data, jnp.zeros(2), jnp.array([1., 0]), max_hits=3)
    np.testing.assert_array_equal(result[2:], [2, 1])
    np.testing.assert_array_equal(np.sort(result[1]), [-1, 0, 2])
    np.testing.assert_array_equal(np.sort(result[0]), [1, 3, jnp.inf])


def test_ray_first_orders_finite_hit_before_overflowing_crossing():
    primitive = Segments2()
    d = 2.0**-46
    data = primitive.data([[2 * d, -1], [d, -1]], [[2.0**78, 2.0**125], [2.0**84, 1]])
    index = bvh.build(primitive, data, builder="lbvh", config=Config(leaf_size_threshold=1))
    query = bind_rays(index.spec, "first", exclude=True)
    time, ids, hit, status = query(
        index.data, np.zeros((3, 2), np.float32),
        np.tile(np.array([d, -0.0], np.float32), (3, 1)),
        exclude_face=np.array([-1, 1, 0], np.int32),
    )
    np.testing.assert_array_equal(time, [2.5, 2.5, np.inf])
    np.testing.assert_array_equal(ids, [0, 0, -1])
    np.testing.assert_array_equal(hit, [True, True, False])
    np.testing.assert_array_equal(status, [1, 1, -1])


@pytest.mark.parametrize("mode", ["first", "any", "count", "all"])
@pytest.mark.parametrize("one_hit", [False, True])
def test_ray_cap_rejects_children_outside_padded_slabs(mode, one_hit):
    primitive = Segments2()
    x = np.full(8, 1 + 17 * 2**-23, np.float32)
    if one_hit:
        x[-1] = 0.5
    data = primitive.data(np.column_stack([x, np.full(8, -1)]),
                          np.column_stack([x, 2**np.arange(8)]))
    index = bvh.build(primitive, data, builder="lbvh", config=Config(leaf_size_threshold=1))
    args = {"max_hits": 1} if mode == "all" else {}
    result = bind_rays(index.spec, mode, stack_capacity=1)(index.data, [0, 0], [1, -0.0], 1, **args)
    control = bind_rays(index.spec, mode)(index.data, [0, 0], [1, -0.0], 1, **args)
    for actual, expected in zip(result, control, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert int(result[-1]) == int(one_hit)
    assert int(result[-2]) == int(one_hit)


def test_warp_factory_numeric_and_stack_failures():
    primitive = Points3()
    single = bvh.build(primitive, primitive.data([[0., 0, 0]]))
    nearest = bind_nearest(single.spec, Euclidean())
    assert int(nearest(single.data, jnp.array([1.e30, 0, 0]))[3]) == -1
    assert int(nearest(single.data, jnp.array([1.e30, 0, 0]), .5)[3]) == 0
    rng = np.random.default_rng(4)
    large = bvh.build(primitive, primitive.data(rng.normal(size=(83, 3))))
    limited = bind_nearest(large.spec, Euclidean(), stack_capacity=1)
    assert int(limited(large.data, jnp.zeros(3))[3]) == -1
    @dataclass(frozen=True)
    class InvalidCandidate:
        native: None = None

        def bind(self, primitive):
            @wp.func
            def evaluate_item(query: wp.vec3, item: Any, limit: float):
                score = wp.length_sq(query-item.a)
                return item.a, wp.where(item.a[0] == 0.0 and query[0] == 0.0, wp.nan, score)
            return replace(Euclidean().bind(primitive), evaluate_item=evaluate_item,
                           evaluate=slot_evaluator(wp.vec3, primitive.data_type, primitive.load, evaluate_item))

    index = bvh.build(primitive, primitive.data([[0., 0, 0], [1., 0, 0]]))
    result = bind_nearest(index.spec, InvalidCandidate())(index.data, jnp.array([[0., 0, 0], [2., 0, 0]]))
    np.testing.assert_array_equal(result[1], [jnp.inf, 1.])
    np.testing.assert_array_equal(result[2], [-1, 1])
    np.testing.assert_array_equal(result[3], [-1, 1])
    for capacity in (0, 65):
        with pytest.raises(ValueError, match="stack"):
            bind_nearest(index.spec, stack_capacity=capacity)
        with pytest.raises(ValueError, match="stack"):
            bind_rays(bvh.IndexSpec(Segments2()), "count", stack_capacity=capacity)


def test_warp_factory_negative_infinite_bound_disables_pruning():
    @wp.func
    def bound(query: wp.vec3, lo: wp.vec3, hi: wp.vec3):
        return -wp.inf

    @dataclass(frozen=True)
    class Unpruned:
        native: None = None

        def bind(self, primitive):
            return replace(Euclidean().bind(primitive), node_bound=bound)

    primitive = Points3()
    index = bvh.build(primitive, primitive.data(np.random.default_rng(4).normal(size=(83, 3))))
    queries = jnp.array([[0., 0, 0], [8., 0, 0]])
    normal, unpruned = (jax.jit(bind_nearest(index.spec, metric)) for metric in (Euclidean(), Unpruned()))
    for cap in (jnp.inf, .5):
        for actual, expected in zip(unpruned(index.data, queries, cap), normal(index.data, queries, cap), strict=True):
            np.testing.assert_array_equal(actual, expected)


def test_warp_factory_outward_bounds_and_invalid_geometry():
    class RoundedBounds(IndexedPoints):
        def bounds(self, data):
            return np.full((1, 3), .1), np.full((1, 3), .7)

    Data = namedtuple("IndexedArrays", ["vertices", "indices"])
    data = Data(jnp.full((1, 3), .5), jnp.array([0], jnp.int32))
    tree, _ = bvh.build(RoundedBounds(), data).data
    assert np.all(np.asarray(tree.node_lower, np.float64) <= .1)
    assert np.all(np.asarray(tree.node_upper, np.float64) >= .7)
    for values in ([[jnp.inf, 0, 0]], [[jnp.nan, 0, 0]]):
        with pytest.raises(ValueError, match="finite"):
            Points3().data(values)
    with pytest.raises(ValueError, match="index"):
        Triangles3().indexed([[0., 0, 0]], [[0, 1, 2]])


@pytest.mark.parametrize("primitive", [Points2(), Points3(), Segments2(), Segments3()], ids=lambda p: type(p).__name__)
def test_warp_tree_splits_collinear_geometry(primitive):
    for scale in (1., 1e-8):
        a = np.zeros((48, *primitive.space.point_shape), np.float32)
        a[:, -1] = np.arange(len(a))*scale
        b = a.copy()
        b[:, -1] += .25*scale
        raw = primitive.data(a) if isinstance(primitive, (Points2, Points3)) else primitive.data(a, b)
        tree, _ = bvh.build(primitive, raw, config=Config(leaf_size_threshold=4)).data
        assert np.max(tree.node_leaf_count) <= 4
        np.testing.assert_array_equal(np.sort(tree.prim_ids), np.arange(len(a)))


@warp_struct
class MaskedData:
    vertices: wp.array(dtype=wp.vec3)
    indices: wp.array(dtype=wp.int32)
    node_mask: wp.array(dtype=wp.bool)


@pytest.mark.parametrize("cache_bounds", [False, True])
def test_warp_factory_metric_uses_dynamic_node_data(cache_bounds):
    @dataclass(frozen=True)
    class MaskedPoints(IndexedPoints):
        data_type: object = MaskedData

    @dataclass(frozen=True)
    class MaskedMetric:
        native: None = None

        def bind(self, primitive):
            base = Euclidean().bind(primitive)

            @wp.func
            def bound(q: wp.vec3, tree: Any, data: Any, node: int):
                if not data.node_mask[node]:
                    return wp.inf
                return wp.static(base.node_bound)(q, tree.node_lower[node], tree.node_upper[node])

            @wp.func
            def refine(q: wp.vec3, tree: Any, data: Any, node: int):
                if q[1] > 0.0:
                    return wp.nan
                return 0.0

            return replace(base, node_refinements=(NodeRefinement(bound), NodeRefinement(refine)))

    Data = namedtuple("MaskedArrays", ["vertices", "indices", "node_mask"])
    primitive = MaskedPoints()
    data = Data(jnp.zeros((1, 3)), jnp.array([0], jnp.int32), jnp.empty((0,), jnp.bool_))
    tree, geometry = bvh.build(primitive, data).data
    nearest = jax.jit(bind_nearest(bvh.IndexSpec(primitive), MaskedMetric(), cache_bounds=cache_bounds))
    geometry = geometry._replace(node_mask=jnp.ones((1,), jnp.bool_))
    assert int(nearest(bvh.IndexData(tree, geometry), jnp.zeros(3))[3]) == 1
    assert int(nearest(bvh.IndexData(tree, geometry), jnp.array([0., 1., 0.]))[3]) == -1
    geometry = geometry._replace(node_mask=jnp.zeros((1,), jnp.bool_))
    assert int(nearest(bvh.IndexData(tree, geometry), jnp.zeros(3))[3]) == 0


def test_warp_factory_scalar_query_type():
    @dataclass(frozen=True)
    class AxisQuery:
        native: None = None

        def bind(self, primitive):
            base = Euclidean().bind(primitive)

            @wp.func
            def valid(query: float):
                return wp.isfinite(query)

            @wp.func
            def bound(query: float, lo: wp.vec3, hi: wp.vec3):
                return wp.static(base.node_bound)(wp.vec3(query, 0.0, 0.0), lo, hi)

            @wp.func
            def evaluate_item(query: float, item: Any, limit: float):
                delta = item.a-wp.vec3(query, 0.0, 0.0)
                return item.a, wp.dot(delta, delta)

            @wp.func
            def cull(query: float, score: float):
                return score

            return replace(base, query_type=wp.float32, query_shape=(), valid=valid,
                           node_bound=bound, evaluate_item=evaluate_item,
                           evaluate=slot_evaluator(wp.float32, primitive.data_type, primitive.load, evaluate_item),
                           finalize=point_finalizer(wp.float32, primitive.data_type, wp.vec3),
                           item_cull=(ItemCull(cull),), viewpoint=())

    primitive = Points3()
    index = bvh.build(primitive, primitive.data([[0., 0, 0], [2., 0, 0]]))
    nearest = jax.jit(bind_nearest(index.spec, AxisQuery()))
    np.testing.assert_array_equal(nearest(index.data, jnp.array([[0., 1., 2.]]))[2], [[0, 0, 1]])
    np.testing.assert_array_equal(nearest(index.data, jnp.float32(3))[1], 1)


# Nearest callback API: raw scores and independent brute-force references.
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("cache_bounds", [False, True])
def test_weighted_callbacks_pruning_and_nested_vmap(dimension, cache_bounds):
    primitive = (Points2() if dimension == 2 else Points3())
    weights = np.array([.01, 16., .5][:dimension], np.float32)
    rng = np.random.default_rng(2026)
    points = rng.uniform(-15, 15, (97, dimension)).astype(np.float32)
    # Euclidean prefers the first point; weighted score prefers the second.
    # The second point's Euclidean box bound exceeds its weighted score.
    points[:2] = np.array([[0., 1., 0.], [5., 0., 0.]], np.float32)[:, :dimension]
    queries = rng.normal(size=(2, 7, dimension)).astype(np.float32)
    queries[0, 0] = 0
    scores = np.sum((queries[..., None, :]-points)**2*weights, axis=-1)
    expected = scores.argmin(axis=-1)
    euclidean = np.sum((queries[0, 0]-points)**2, axis=-1).argmin()
    assert expected[0, 0] != euclidean
    index = bvh.build(primitive, primitive.data(points), config=Config(leaf_size_threshold=1))
    tree, data = index.data
    assert len(tree.node_left) > 3
    evaluate, bound = weighted_callbacks(dimension, tuple(float(w) for w in weights))
    nearest = bind_nearest(index.spec, evaluate=evaluate, lower_bound=bound, cache_bounds=cache_bounds)
    run = jax.jit(jax.vmap(jax.vmap(nearest, in_axes=(None, 0)), in_axes=(None, 0)))
    point, score, ids, status = run(index.data, queries)
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_allclose(score, scores.min(axis=-1), rtol=3e-6)
    np.testing.assert_allclose(point, points[expected])
    np.testing.assert_array_equal(status, 1)


def test_callback_raw_cap_closed_boundary_ties_and_invalid():
    primitive = Points2()
    evaluate, bound = weighted_callbacks(2, (1., 4.))
    nearest = bind_nearest(bvh.IndexSpec(primitive), evaluate=evaluate, lower_bound=bound)
    index = bvh.build(primitive, primitive.data([[0., 1.], [0., -1.]]), config=Config(leaf_size_threshold=1))
    queries = np.zeros((8, 2), np.float32)
    queries[-1, 0] = np.nan
    caps = np.array([0., 2., np.nextafter(np.float32(4), np.float32(0)), 4., np.inf, -1., np.nan, 4.], np.float32)
    point, score, ids, status = jax.jit(nearest)(index.data, queries, caps)
    np.testing.assert_array_equal(status, [0, 0, 0, 1, 1, -1, -1, -1])
    assert np.isin(ids[3:5], [0, 1]).all()
    np.testing.assert_array_equal(ids[status != 1], -1)
    np.testing.assert_array_equal(score[3:5], 4.)
    assert np.isposinf(np.asarray(score)[[0, 1, 2, 5, 6, 7]]).all()
    np.testing.assert_array_equal(point[3:5], np.array([[0., 1.], [0., -1.]])[ids[3:5]])
    built_index = bvh.build(primitive, primitive.data(np.empty((0, 2))))
    result = nearest(built_index.data, jnp.zeros(2))
    assert int(result[2]) == -1 and int(result[3]) == 0 and np.isposinf(result[1])
    assert nearest(index.data, jnp.empty((2, 0, 2)))[0].shape == (2, 0, 2)
    with pytest.raises(ValueError, match="trailing shape"):
        nearest(index.data, jnp.zeros(3))


def test_callback_specialization_identity_and_separation():
    primitive = Points2()
    evaluate, bound = weighted_callbacks(2, (.01, 16.))
    other_evaluate, other_bound = weighted_callbacks(2, (16., .01))
    first = bind_nearest(bvh.IndexSpec(primitive), evaluate=evaluate, lower_bound=bound)
    assert first.kernel is bind_nearest(bvh.IndexSpec(primitive), evaluate=evaluate, lower_bound=bound).kernel
    variants = [bind_nearest(bvh.IndexSpec(primitive), evaluate=e, lower_bound=b) for e, b in
                [(other_evaluate, bound), (evaluate, other_bound), (other_evaluate, other_bound)]]
    assert all(v.kernel is not first.kernel for v in variants)
    assert first.kernel is not bind_nearest(bvh.IndexSpec(primitive), Euclidean()).kernel
    index = bvh.build(primitive, primitive.data([[0., 1.], [5., 0.]]))
    for query, expected in [(first, 1), (variants[-1], 0), (first, 1)]:
        assert int(jax.jit(query)(index.data, jnp.zeros(2))[2]) == expected


def test_callback_argument_errors():
    evaluate, bound = weighted_callbacks(2, (1., 1.))
    for kwargs in ({"evaluate": evaluate}, {"lower_bound": bound},
                   {"metric": Euclidean(), "evaluate": evaluate, "lower_bound": bound},
                   {"metric": Euclidean(), "evaluate": evaluate},
                   {"metric": Euclidean(), "lower_bound": bound}):
        with pytest.raises((TypeError, ValueError)):
            bind_nearest(bvh.IndexSpec(Points2()), **kwargs)


def test_custom_balls_without_euclidean_hook():
    rng = np.random.default_rng(77)
    centers = rng.normal(size=(41, 3)).astype(np.float32)*4
    radii = rng.uniform(.1, 1., 41).astype(np.float32)
    queries = rng.normal(size=(19, 3)).astype(np.float32)*4
    queries[0] = centers[0]  # Interior: closest point is the query itself.
    delta = queries[:, None]-centers
    lengths = np.linalg.norm(delta, axis=-1)
    scores = np.maximum(lengths-radii, 0)**2
    ids = scores.argmin(axis=-1)
    factors = np.minimum(1., radii/np.maximum(lengths, np.finfo(np.float32).tiny))
    candidates = centers+delta*factors[..., None]
    built_index = bvh.build(Balls(), BallArrays(jnp.asarray(centers), jnp.asarray(radii)), config=Config(leaf_size_threshold=1))
    nearest = jax.jit(bind_nearest(bvh.IndexSpec(Balls()), evaluate=ball_evaluate, lower_bound=ball_lower_bound))
    point, score, index, status = nearest(built_index.data, queries)
    np.testing.assert_array_equal(index, ids)
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_allclose(score, scores.min(axis=-1), rtol=4e-6, atol=2e-6)
    np.testing.assert_allclose(point, candidates[np.arange(len(ids)), ids], rtol=3e-6, atol=2e-6)


@pytest.mark.parametrize("kind", ["negative", "infinite", "nan"])
def test_callback_invalid_candidate_scores(kind):
    @wp.func(module="unique")
    def evaluate(q: wp.vec2, item: Any):
        score = float(-1.0)
        if wp.static(kind == "infinite"):
            score = wp.inf
        if wp.static(kind == "nan"):
            score = wp.nan
        return item.a, score

    @wp.func
    def lower_bound(q: wp.vec2, lo: wp.vec3, hi: wp.vec3):
        return 0.0

    primitive = Points2()
    built_index = bvh.build(primitive, primitive.data([[0., 0.]]))
    nearest = bind_nearest(built_index.spec, evaluate=evaluate, lower_bound=lower_bound)
    _, score, index, status = jax.jit(nearest)(built_index.data, jnp.zeros(2))
    assert int(status) == -1 and int(index) == -1 and np.isposinf(score)


@wp.func_native("""
float dx = lo[0] > q[0] ? lo[0]-q[0] : (q[0] > hi[0] ? q[0]-hi[0] : 0.0f);
float dy = lo[1] > q[1] ? lo[1]-q[1] : (q[1] > hi[1] ? q[1]-hi[1] : 0.0f);
return 0.01f*dx*dx + 16.0f*dy*dy;
""")
def native_weighted_bound(q: wp.vec2, lo: wp.vec3, hi: wp.vec3) -> float: ...


def test_callback_native_bound_and_single_fused_batched_launch():
    primitive = Points2()
    evaluate, _ = weighted_callbacks(2, (.01, 16.))
    built_index = bvh.build(primitive, primitive.data([[0., 1.], [5., 0.]]),
                            config=Config(leaf_size_threshold=1))
    nearest = jax.jit(bind_nearest(built_index.spec, evaluate=evaluate, lower_bound=native_weighted_bound))
    queries = jnp.zeros((2, 3, 2))
    # A whole query batch must remain one fused Warp FFI launch.
    lowered = nearest.lower(built_index.data, queries, .25)
    assert lowered.as_text().count("stablehlo.custom_call") == 1
    point, score, index, status = nearest(built_index.data, queries, .25)
    np.testing.assert_array_equal(index, np.ones((2, 3), np.int32))
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_allclose(score, .25)
    np.testing.assert_allclose(point, np.broadcast_to([5., 0.], (2, 3, 2)))
