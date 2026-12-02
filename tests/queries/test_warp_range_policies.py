"""Typed traversal and exact radius policy composition on CPU."""
from sengi import bvh
from collections import namedtuple
import ctypes
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from sengi.metrics.nearest import projected_euclidean
from sengi.geometry.space import Space3
from sengi.primitives.points import Points2, Points3
from sengi.primitives.points.types import PointItem3
from sengi.primitives.segments import Segments2, Segments3
from sengi.bvh import Config
from sengi.bvh.device_tree import DeviceTree, pack_built_tree
from sengi.metrics.nearest import Euclidean, NearestCallbacks, NodeFilter, NodeRefinement
from sengi.queries.radius import RadiusAccumulator
from sengi.queries.radius import bind as bind_radius
from sengi.queries.candidates import candidate_functions
from sengi.queries.results import ResultPolicy
from sengi.bvh.traversal.policy import make_traversal, make_traversal_state
from sengi.warp.contracts import TraversalHints, make_struct, struct_fields, warp_struct
from sengi.warp.native import native_options
from tests.support._warp_device import device_payload, run_kernel


@wp.func
def score(q: wp.vec3, item: PointItem3):
    d = q - item.a
    return item.a, d[0] * d[0] + 4.0 * d[1] * d[1] + d[2] * d[2]


@wp.func
def bound(q: wp.vec3, lo: wp.vec3, hi: wp.vec3):
    d = wp.max(lo - q, wp.max(q - hi, wp.vec3(0.0)))
    return d[0] * d[0] + 4.0 * d[1] * d[1] + d[2] * d[2]


@wp.func
def accept(q: wp.vec3, item: PointItem3):
    return item.a[0] >= 0.0


def _radius_count_device(query, data, points, caps):
    primitive = query.primitive
    Vec, Geometry = primitive.space.point_type, primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry, points: wp.array(dtype=Vec),
                 caps: wp.array(dtype=float), values: wp.array(dtype=int), statuses: wp.array(dtype=int)):
        i = wp.tid()
        value, status = wp.static(query.device)(points[i], caps[i], tree, geometry)
        values[i] = value
        statuses[i] = status

    device = wp.device_from_jax(jax.devices()[0])
    tree, geometry = data
    inputs = [device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device),
              wp.array(points, dtype=Vec, device=device), wp.array(caps, dtype=float, device=device)]
    return run_kernel(evaluate, len(points), inputs, [(len(points), int)] * 2,
                      queries=(query,), device=device)


@pytest.mark.parametrize("cached_hint", [False, True])
def test_packed_count_deferral_precedence_and_cache(cached_hint):
    @dataclass(frozen=True)
    class Metric:
        native = None

        def bind(self, primitive):
            cached = frozenset({"radius"}) if cached_hint else frozenset()
            return replace(Euclidean().bind(primitive), traversal_hints=TraversalHints(cached_bounds_for=cached))

    spec, metric = bvh.IndexSpec(Points3()), Metric()
    default = bind_radius(spec, metric, mode="count")
    assert default is bind_radius(spec, metric, mode="count", cache_bounds=False)
    assert default.describe()["components"]["deferred"] == "packed_metadata"
    explicit_cached = bind_radius(spec, metric, mode="count", cache_bounds=True)
    assert explicit_cached.describe()["components"]["deferred"] == "cached_bound"
    assert explicit_cached is not default
    hinted = "cached_bound" if cached_hint else "recomputed_bound"
    assert bind_radius(spec, metric).describe()["components"]["deferred"] == hinted
    indexed = bind_radius(spec, metric, mode="count", packed_nodes=False)
    assert indexed.describe()["components"]["deferred"] == hinted


@pytest.mark.parametrize("cache_bounds", [True, False, None])
def test_radius_host_custom_metric_closed_caps_invalid_empty_and_jit(cache_bounds):
    primitive = Points3()
    index = bvh.build(primitive, primitive.data([[-1., 0., 0.], [0., 1., 0.],
                                                       [0., -1., 0.], [5., 0., 0.]]))
    metric = NearestCallbacks(score, bound)
    queries = jnp.zeros((7, 3)).at[6, 0].set(jnp.nan)
    caps = jnp.array([0., 4., jnp.nextafter(jnp.float32(4.), jnp.float32(0.)),
                      25., jnp.inf, -1., 4.])
    any_query = bind_radius(index.spec, metric, predicate=accept,
                            cache_bounds=cache_bounds)
    count_query = bind_radius(index.spec, metric, predicate=accept, mode="count",
                              cache_bounds=cache_bounds)
    any_value, any_status = jax.jit(any_query)(index.data, queries, caps)
    count, status = jax.jit(count_query)(index.data, queries, caps)
    np.testing.assert_array_equal(any_value, [False, True, False, True, True, False, False])
    np.testing.assert_array_equal(count, [0, 2, 0, 3, 3, 0, 0])
    np.testing.assert_array_equal(status, [0, 1, 0, 1, 1, -1, -1])
    np.testing.assert_array_equal(any_status, status)
    built_index = bvh.build(primitive, primitive.data(np.empty((0, 3))))
    assert int(count_query(built_index.data, jnp.zeros(3), 4.)[1]) == 0


@pytest.mark.parametrize("primitive,make_source", [
    (Points2(), lambda p, x, y: p.data(x)),
    (Segments2(), lambda p, x, y: p.data(x - y, x + y)),
    (Points3(), lambda p, x, y: p.data(x)),
    (Segments3(), lambda p, x, y: p.data(x - y, x + y)),
], ids=["points2", "segments2", "points3", "segments3"])
@pytest.mark.parametrize("group_leaves", [False, True])
def test_radius_count_preserves_node_admission_on_both_entry_points(primitive, make_source, group_leaves):
    Vec, Geometry = primitive.space.point_type, primitive.data_type

    @wp.func
    def allowed(query: Vec, tree: DeviceTree, geometry: Geometry, node: int):
        return tree.node_lower[node][0] <= 3.0

    @wp.func
    def refinement(query: Vec, tree: DeviceTree, geometry: Geometry, node: int):
        if query[1] > 0.0 and tree.node_left[node] < 0:
            return wp.nan
        return 0.0

    @dataclass(frozen=True)
    class FilteredMetric:
        native = None

        def bind(self, primitive):
            return replace(Euclidean().bind(primitive), node_filters=(NodeFilter(allowed),),
                           node_refinements=(NodeRefinement(refinement),))

    dim = primitive.space.dimension
    points = np.zeros((4, dim), np.float32)
    points[:, 0] = [1, 2, 3, 4]
    delta = np.zeros(dim, np.float32)
    delta[1] = .5
    index = bvh.build(primitive, make_source(primitive, points, delta),
                      config=Config(leaf_size_threshold=1))
    query = bind_radius(index.spec, FilteredMetric(), mode="count", group_leaves=group_leaves)
    assert query.describe()["components"]["deferred"] == "packed_metadata"
    points = np.zeros((4, dim), np.float32)
    points[2, 1] = .25
    caps = np.array([3, 4, 4, -1], dtype=np.float32)
    expected = ([3, 3, 0, 0], [1, 1, -1, -1])
    np.testing.assert_array_equal(jax.jit(query)(index.data, points, caps), expected)
    np.testing.assert_array_equal(_radius_count_device(query, index.data, points, caps), expected)


@pytest.mark.parametrize("group_leaves", [False, True])
@pytest.mark.parametrize("builder", ["sah", "asymmetric_payload"])
def test_packed_count_preserves_single_slot_success(builder, group_leaves):
    primitive = Points3()
    if builder == "sah":
        source = primitive.data([[0., 0., 0.], [1., 0., 0.], [100., 0., 0.]])
        index = bvh.build(primitive, source, config=Config(leaf_size_threshold=1))
        spec, data = index.spec, index.data
        points, caps = np.float32([[100., 0., 0.]]), np.float32([100.])
    else:
        source = primitive.data([[2., 0., 0.], [3., 0., 0.], [1., 0., 0.]])
        lower = np.float32([[1., 0., 0.], [2., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]])
        upper = lower.copy()
        upper[:2, 0] = 3.
        # The right leaf is closer than the left subtree, which splits again.
        payload = bvh.BVHPayload(lower, upper, np.int32([1, 3, -1, -1, -1]),
                                 np.int32([2, 4, -1, -1, -1]), np.int32([0, 0, 2, 0, 1]),
                                 np.int32([0, 0, 1, 1, 1]), np.arange(3, dtype=np.int32), np.int32(0))
        spec = bvh.IndexSpec(primitive)
        data = bvh.IndexData(*pack_built_tree(spec, source, payload, *primitive.bounds(source)))
        points, caps = np.float32([[0., 0., 0.]]), np.float32([3.])
    right = int(data.tree.node_right[0])
    assert int(data.tree.node_leaf_count[right]) == 1
    query = bind_radius(spec, mode="count", stack_capacity=1, group_leaves=group_leaves)
    assert query.describe()["components"]["deferred"] == "packed_metadata"
    np.testing.assert_array_equal(jax.jit(query)(data, points, caps), ([3], [1]))
    np.testing.assert_array_equal(_radius_count_device(query, data, points, caps), ([3], [1]))


@pytest.mark.parametrize("adjacent", [True, False])
def test_grouped_count_coalesces_only_adjacent_admitted_leaves(adjacent):
    primitive = Points3()
    source = primitive.data(np.column_stack((np.arange(4), np.zeros((4, 2)))))
    lower = np.zeros((7, 3), np.float32)
    upper = lower.copy()
    lower[:, 0] = [0, 0, 2, 0, 1, 2, 3]
    upper[:, 0] = [3, 1, 3, 0, 1, 2, 3]
    slots = [0, 1, 2, 3] if adjacent else [0, 2, 1, 3]
    payload = bvh.BVHPayload(lower, upper, np.int32([1, 3, 5, -1, -1, -1, -1]),
                             np.int32([2, 4, 6, -1, -1, -1, -1]), np.int32([0, 0, 0, *slots]),
                             np.int32([0, 0, 0, 1, 1, 1, 1]), np.int32(slots), np.int32(0))
    spec = bvh.IndexSpec(primitive)
    data = bvh.IndexData(*pack_built_tree(spec, source, payload, *primitive.bounds(source)))
    query = bind_radius(spec, mode="count", stack_capacity=1, group_leaves=True)
    assert query.describe()["components"]["leaf_ranges"] == "coalesced"
    points = np.zeros((2, 3), np.float32)
    # The second cap admits only the first leaf, so it visits only that range.
    caps = np.float32([3., 0.])
    expected = ([4, 1], [1, 1]) if adjacent else ([0, 1], [-1, 1])
    np.testing.assert_array_equal(jax.jit(query)(data, points, caps), expected)
    np.testing.assert_array_equal(_radius_count_device(query, data, points, caps), expected)


def test_packed_count_distinguishes_unbounded_root_overflow_from_a_miss():
    @wp.func
    def overflow_score(query: wp.vec3, item: PointItem3):
        return item.a, wp.inf

    @wp.func
    def overflow_bound(query: wp.vec3, lower: wp.vec3, upper: wp.vec3):
        return wp.inf

    primitive = Points3()
    index = bvh.build(primitive, primitive.data([[2.**100, 0., 0.]]))
    metric = NearestCallbacks(overflow_score, overflow_bound)
    count = bind_radius(index.spec, metric, mode="count")
    values, statuses = jax.jit(count)(index.data, np.zeros((2, 3), np.float32), [4., np.inf])
    np.testing.assert_array_equal(values, [0, 0])
    np.testing.assert_array_equal(statuses, [0, -1])


def test_traversal_validation():
    State = make_traversal_state("PolicyValidationState", {"visits": wp.int32})
    assert tuple(struct_fields(State)) == ("limit", "failed", "stop", "visits")
    with pytest.raises(ValueError, match="reserved"):
        make_traversal_state("Invalid", {"limit": wp.int32})


class NativePointer(ctypes.Structure):
    _fields_ = [("pointer", ctypes.POINTER(ctypes.c_float))]


wp.build_experimental.add_native_type(NativePointer, native_name="SengiTestNativePointer")
_POINTER_PROVIDER = SimpleNamespace(build_options=native_options(
    preamble="struct SengiTestNativePointer { float *pointer; };"
))


@wp.struct
class AccumState:
    limit: float
    failed: bool
    stop: bool
    count: wp.int32
    total: wp.float32
    matched: bool
    opaque: NativePointer


@wp.struct
class AccumResult:
    count: wp.int32
    total: wp.float32


@wp.func
def accum_init(query: wp.vec3, cap: float):
    state = AccumState()
    state.limit = cap
    return state


@wp.func
def accum_update(query: wp.vec3, item: PointItem3, point: wp.vec3,
                 value: float, index: int, state: wp.ref[AccumState]):
    state.count += 1
    state.total += value + wp.abs(point[1])
    if state.count == 2:
        state.stop = True


@wp.func
def accum_finish(state: AccumState):
    return AccumResult(state.count, state.total)


@wp.struct
class WalkContext:
    max_x: float


@wp.struct
class WalkState:
    limit: wp.float32
    failed: bool
    stop: bool
    visits: wp.int32
    opaque: NativePointer

    @property
    def limit(self):
        return wp.float32(0.0)


@wp.func
def walk_bound(ctx: WalkContext, tree: DeviceTree, node: int,
               lo: wp.vec3, hi: wp.vec3, state: wp.ref[WalkState]):
    return 0.0, lo[0] <= ctx.max_x, False


@wp.func
def walk_visit(ctx: WalkContext, tree: DeviceTree, node: int, begin: int,
               end: int, tag: bool, state: wp.ref[WalkState]):
    for slot in range(begin, end):
        state.visits += 1
        state.stop = True
        return


def test_radius_and_result_policies_validate_warp_inputs():
    class StructLookalike:
        vars = AccumState.vars
        ctype = AccumState.ctype

    @warp_struct
    class InvalidState:
        limit: wp.float64
        failed: bool
        stop: bool
        matched: wp.uint8

    @warp_struct
    class MissingField:
        matched = wp.bool(False)

    spec = bvh.IndexSpec(Points3())
    with pytest.raises(TypeError, match="evaluate and lower_bound must be decorated Warp functions"):
        bind_radius(spec, evaluate=lambda q, item: (q, 0.0), lower_bound=bound)
    with pytest.raises(TypeError, match="predicate must be a decorated Warp function or implement"):
        bind_radius(spec, predicate=lambda q, item: True)
    with pytest.raises(TypeError, match="accumulator must be a RadiusAccumulator"):
        bind_radius(spec, mode="accumulate", accumulator=accept)
    with pytest.raises(TypeError, match="accumulator state must be a Warp struct"):
        RadiusAccumulator(StructLookalike, accum_init, accum_update, accum_finish)
    with pytest.raises(TypeError, match="traversal state must be a Warp struct"):
        make_traversal(WalkContext, StructLookalike, walk_bound, walk_visit)
    with pytest.raises(TypeError, match="'limit' with dtype float32"):
        make_traversal(WalkContext, InvalidState, walk_bound, walk_visit)
    with pytest.raises(TypeError, match="'matched' with dtype bool"):
        RadiusAccumulator(InvalidState, accum_init, accum_update, accum_finish)
    with pytest.raises(TypeError, match="'matched' with dtype bool"):
        RadiusAccumulator(MissingField, accum_init, accum_update, accum_finish)
    with pytest.raises(TypeError, match="'matched' with dtype bool"):
        RadiusAccumulator(make_traversal_state("MissingMatched", {}), accum_init, accum_update, accum_finish)
    with pytest.raises(TypeError, match="result_type must be a decorated Warp struct"):
        ResultPolicy(StructLookalike, accum_finish)


def test_direct_device_accumulation_and_public_walk():
    primitive = Points3()
    tree, data = bvh.build(primitive, primitive.data([[0., 1., 0.], [0., -1., 0.],
                                                       [5., 0., 0.]])).data
    accumulator = RadiusAccumulator(AccumState, accum_init, accum_update, accum_finish)
    radius = bind_radius(bvh.IndexSpec(primitive), NearestCallbacks(score, bound),
                         mode="accumulate", accumulator=accumulator)
    with patch.object(wp, "kernel", side_effect=AssertionError("standalone traversal created a Warp kernel")):
        traversal = make_traversal(WalkContext, WalkState, walk_bound, walk_visit)
    assert not hasattr(traversal, "kernel")
    Geometry = primitive.data_type
    radius_fn, walk_fn = radius.device, traversal.device

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(tree: DeviceTree, geometry: Geometry, values: wp.array(dtype=wp.int32),
               totals: wp.array(dtype=wp.float32), statuses: wp.array(dtype=wp.int32),
               visits: wp.array(dtype=wp.int32)):
        i = wp.tid()
        cap = wp.where(i == 0, 4.0, wp.where(i == 1, 0.0, -1.0))
        result, status = wp.static(radius_fn)(wp.vec3(0.0), cap, tree, geometry)
        state = WalkState()
        state.limit = 0.0
        wp.static(walk_fn)(tree, WalkContext(10.0), state)
        values[i] = result.count
        totals[i] = result.total
        statuses[i] = status
        visits[i] = state.visits

    device = wp.device_from_jax(jax.devices()[0])
    counts, totals, statuses, visits = run_kernel(
        kernel, 3, [device_payload(DeviceTree, tree, device),
                    device_payload(Geometry, data, device)],
        [((3,), wp.int32), ((3,), wp.float32), ((3,), wp.int32), ((3,), wp.int32)],
        queries=(radius, traversal, _POINTER_PROVIDER), device=device,
    )
    np.testing.assert_array_equal(counts, [2, 0, 0])
    np.testing.assert_array_equal(totals, [10., 0., 0.])
    np.testing.assert_array_equal(statuses, [1, 0, -1])
    np.testing.assert_array_equal(visits, [1, 1, 1])


def test_accumulator_tightens_limit_before_testing_a_deferred_leaf():
    @wp.func
    def score_with_failure(query: wp.vec3, item: PointItem3):
        if item.a[0] == 5.0:
            return item.a, wp.nan
        return score(query, item)

    @wp.func
    def tighten(query: wp.vec3, item: PointItem3, point: wp.vec3,
                value: float, index: int, state: wp.ref[AccumState]):
        state.limit = value
        state.count += 1

    primitive = Points3()
    index = bvh.build(primitive, primitive.data([[1., 0., 0.], [5., 0., 0.]]),
                      config=Config(leaf_size_threshold=1))
    accumulator = RadiusAccumulator(AccumState, accum_init, tighten, accum_finish)
    query = bind_radius(index.spec, NearestCallbacks(score_with_failure, bound),
                        mode="accumulate", accumulator=accumulator)
    assert query.describe()["components"]["deferred"] == "recomputed_bound"
    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry, output: wp.array(dtype=int)):
        result, status = wp.static(query.device)(wp.vec3(0.0), 25.0, tree, geometry)
        output[0] = result.count
        output[1] = status

    device = wp.device_from_jax(jax.devices()[0])
    tree, geometry = index.data
    inputs = [device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device)]
    result, = run_kernel(evaluate, 1, inputs, [(2, int)], queries=(query, _POINTER_PROVIDER), device=device)
    np.testing.assert_array_equal(result, [1, 1])


@pytest.mark.parametrize("kind", ["pointer", "vector", "float64", "array", "nested", "empty"])
def test_knn_candidate_payload_native_layout(kind):
    fields = {
        "pointer": NativePointer,
        "vector": wp.vec3,
        "float64": wp.float64,
        "array": wp.array(dtype=float),
        "nested": make_struct("NestedCandidateTestPayload", {"value": wp.float64}),
    }
    Payload = make_struct("CandidateTestPayload", {} if kind == "empty" else {"value": fields[kind]})
    candidates = candidate_functions(4, Payload)
    Storage = candidates.storage
    add, read, count = candidates.add, candidates.payload, candidates.count

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(output: wp.array[wp.int32]):
        storage = Storage()
        wp.static(add)(storage, 0.0, 3, Payload())
        payload = Payload()
        wp.static(read)(storage, 0, payload)
        output[0] = wp.static(count)(storage)

    output, = run_kernel(kernel, 1, [], [((1,), wp.int32)],
                         queries=(candidates, _POINTER_PROVIDER), device=wp.device_from_jax(jax.devices()[0]))
    np.testing.assert_array_equal(output, [1])


@warp_struct
class ExternalData:
    vertices: wp.array(dtype=wp.vec3)
    indices: wp.array(dtype=wp.int32)


@wp.func
def external_load(data: Any, slot: int):
    return data.vertices[data.indices[slot]]


@wp.func
def external_bounds(item: wp.vec3):
    return item, item


@wp.func
def external_closest(query: wp.vec3, item: wp.vec3):
    return item


@dataclass(frozen=True)
class ExternalPoints:
    native: None = None
    space: Space3 = Space3()
    data_type: object = ExternalData
    load: object = external_load
    bounds_of_item: object = external_bounds
    item_type = wp.vec3
    euclidean = projected_euclidean(Space3(), ExternalData, external_load, external_closest)

    def bounds(self, data):
        points = np.asarray(data.vertices)[np.asarray(data.indices)]
        return points, points

    def pack(self, data, ids):
        return data._replace(indices=data.indices[ids])


@pytest.mark.parametrize("group_leaves", [False, True])
def test_external_primitive_and_stack_failure(group_leaves):
    Host = namedtuple("ExternalHost", "vertices indices")
    primitive = ExternalPoints()
    vertices = jnp.zeros((8, 3), jnp.float32).at[:, 0].set(3 * jnp.arange(8))
    data = Host(vertices, jnp.arange(8, dtype=jnp.int32))
    index = bvh.build(primitive, data, config=Config(leaf_size_threshold=1))
    count = bind_radius(index.spec, Euclidean(), mode="count")
    values, statuses = jax.jit(count)(index.data, jnp.zeros((2, 3)),
                                       jnp.array([3., 2.]))
    np.testing.assert_array_equal(values, [2, 1])
    np.testing.assert_array_equal(statuses, [1, 1])
    limited = bind_radius(index.spec, Euclidean(), mode="count", stack_capacity=1,
                          group_leaves=group_leaves)
    assert limited.describe()["components"]["deferred"] == "packed_metadata"
    points, caps = np.zeros((1, 3), np.float32), np.float32([np.inf])
    np.testing.assert_array_equal(jax.jit(limited)(index.data, points, caps), ([0], [-1]))
    np.testing.assert_array_equal(_radius_count_device(limited, index.data, points, caps), ([0], [-1]))
