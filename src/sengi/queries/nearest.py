"""Nearest queries with static primitive and metric callbacks."""
from dataclasses import dataclass
from typing import Generic, TypeVar

import jax.numpy as jnp
import warp as wp

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.warp.launch import ArrayQuery, BoundQuery, bind_device_query, bind_query, cache_query
from sengi.warp.arrays import array_reader
from sengi.bvh.traversal.scheduling import make_walk
from sengi.warp.contracts import make_struct
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI
from sengi.metrics.specialization import (
    bind_metric, bind_predicate, metric_functions, metric_native_providers, resolve_metric,
)
from sengi.queries.results import ResolvedResultBuilder, resolve_result


_read_id = array_reader(wp.int32)


def prepare_nearest(ops, queries, max_distance):
    queries = jnp.asarray(queries, jnp.float32)
    tail = ops.query_shape
    if tail and queries.shape[-len(tail):] != tail:
        raise ValueError(f"expected queries with trailing shape {tail}")
    shape = queries.shape[:-len(tail)] if tail else queries.shape
    cap = jnp.broadcast_to(jnp.asarray(max_distance, jnp.float32), shape).reshape((-1,))
    return queries.reshape((-1,)+tail), cap, shape


HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
QueryT = TypeVar("QueryT")
ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class NearestQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT]):
    ops: object

    def __call__(self, data, queries, max_distance=jnp.inf, *, order=None):
        tree, geometry = data
        queries, cap, shape = prepare_nearest(self.ops, queries, max_distance)
        return self.launch(tree, geometry, shape, queries, cap, order=order)


@dataclass(frozen=True)
class SelectedNearestQuery(BoundQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]):
    """Device-only query with a statically typed caller-owned result."""
    ops: object
    result_policy: ResolvedResultBuilder[QueryT, ItemT, PointT, ResultT]


def bind(spec, metric=None, *, arithmetic: Arithmetic = FP32, evaluate=None, lower_bound=None, predicate=None,
                 stack_capacity=STACK_CAPACITY, block_dim=64, cache_bounds=None,
                 packed_nodes=True, group_leaves=None, result_policy=None):
    """Specialize a fused nearest query using a metric or two static Warp callbacks.

    Callback scores and ``max_distance`` caps share units without conversion.
    ``evaluate(query, item)`` returns a point and a finite nonnegative score;
    ``lower_bound(query, box_lower, box_upper)`` must conservatively bound that
    score, including float32 rounding. Box endpoints are always ``wp.vec3``.
    By default the query uses the Euclidean metric and the primitive's space.
    """
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    metric = resolve_metric(metric, evaluate, lower_bound, "nearest.bind")
    ops = bind_metric(primitive, metric, arithmetic)
    predicate = bind_predicate(primitive, predicate, ops, arithmetic)
    hints = ops.traversal_hints
    cache_bounds = "nearest" in hints.cached_bounds_for if cache_bounds is None else bool(cache_bounds)
    group_leaves = hints.grouped_leaves if group_leaves is None else bool(group_leaves)
    packed_nodes = bool(packed_nodes)
    if result_policy is not None:
        result_policy = resolve_result(result_policy, primitive)
    return _make_nearest(primitive, arithmetic, ops, predicate=predicate,
                         stack_capacity=stack_capacity, block_dim=block_dim,
                         cache_bounds=cache_bounds, packed_nodes=packed_nodes,
                         group_leaves=group_leaves, result_policy=result_policy)


@cache_query
def _make_nearest(primitive, arithmetic, ops, *, predicate=None,
                  stack_capacity=STACK_CAPACITY, block_dim=64, cache_bounds=True,
                  packed_nodes=True, group_leaves=False, result_policy=None):
    if not 1 <= stack_capacity <= STACK_CAPACITY or not 1 <= block_dim <= 1024:
        raise ValueError("invalid stack capacity or block dimension")
    Query, Point, Geometry = ops.query_type, primitive.space.point_type, primitive.data_type
    Context = make_struct("NearestContext", {"query": Query, "geometry": Geometry})
    state_fields = {"limit": wp.float32, "failed": wp.bool, "stop": wp.bool,
                    "slot": wp.int32, "candidate": ops.candidate_type}
    retain_item = result_policy is not None and result_policy.consumes_item
    if retain_item:
        state_fields["item"] = primitive.item_type
    State = make_struct("NearestState", state_fields)

    functions = metric_functions(primitive, ops, Context, State)
    accepts = None if predicate is None else predicate.accepts
    item_test = functions.item_test
    bounds, resume = functions.bounds, functions.resume
    load_item = accepts is not None or item_test is not None or retain_item

    @wp.func
    def visit(ctx: Context, tree: DeviceTree, node: int, begin: int, end: int, tag: bool,
              state: wp.ref[State]):
        for slot in range(begin, end):
            if wp.static(load_item):
                item = wp.static(primitive.load)(ctx.geometry, slot)
                if wp.static(accepts is not None):
                    if not wp.static(accepts)(ctx.query, item):
                        continue
                if wp.static(item_test is not None):
                    admitted, failed = wp.static(item_test)(ctx.query, item, state.limit)
                    state.failed = wp.where(failed, True, state.failed)
                    if not admitted:
                        continue
                candidate, score = wp.static(ops.evaluate_item)(ctx.query, item, state.limit)
            else:
                candidate, score = wp.static(ops.evaluate)(ctx.query, ctx.geometry, slot, state.limit)
            state.failed = wp.where(wp.isfinite(score), state.failed, True)
            # The initial cap is closed. Later candidates must strictly improve the score.
            improves = wp.where(state.slot < 0, score <= state.limit, score < state.limit)
            if wp.where(score >= 0.0, improves, False):
                state.limit = score
                state.candidate = candidate
                state.slot = slot
                if wp.static(retain_item):
                    state.item = item

    walk = make_walk(Context, State, bounds, visit, stack_capacity=stack_capacity,
                     packed_nodes=packed_nodes, resume=None if cache_bounds else resume,
                     group_leaves=group_leaves)

    components = (("node_access", "packed" if packed_nodes else "indexed"),
                  ("scheduling", "grouped" if group_leaves else "flat"),
                  ("deferred", "cached_bound" if cache_bounds else "recomputed_bound"),
                  ("selection", "single"))
    if result_policy is not None:
        Result = result_policy.result_type
        build = result_policy.build

        @wp.func
        def selected(query: Query, cap: float, tree: DeviceTree, geometry: Geometry):
            result = Result()
            if not wp.static(ops.valid)(query) or not (cap >= 0.0):
                return result, -1
            ctx = Context()
            ctx.query = query
            ctx.geometry = geometry
            score_cap = wp.static(ops.to_score)(cap)
            if not (score_cap >= 0.0):
                return result, -1
            state = State()
            state.limit = wp.min(score_cap, 3.4028234e38)
            state.slot = -1
            wp.static(walk)(tree, ctx, state)
            if state.failed:
                return result, -1
            if state.slot < 0:
                return result, 0
            point = wp.static(ops.finalize)(query, geometry, state.candidate)
            distance = wp.static(ops.to_distance)(state.limit)
            if not wp.isfinite(point) or not wp.isfinite(distance) or distance < 0.0:
                return result, -1
            index = _read_id(tree.prim_ids, state.slot)
            if wp.static(retain_item):
                result = wp.static(build)(query, state.item, index, point, distance)
            else:
                result = wp.static(build)(index, point)
            return result, 1

        return bind_device_query(SelectedNearestQuery, primitive, block_dim,
                                 device=selected, abi=TRAVERSAL_ABI, arithmetic=arithmetic,
                                 ops=ops, result_policy=result_policy,
                                 components=(*components, ("output", "custom_struct")),
                                 native_providers=(*metric_native_providers(ops, predicate), result_policy))

    @wp.func
    def nearest(query: Query, cap: float, tree: DeviceTree, geometry: Geometry):
        if not wp.static(ops.valid)(query) or not (cap >= 0.0):
            return Point(0.0), wp.inf, -1, -1
        ctx = Context()
        ctx.query = query
        ctx.geometry = geometry
        score_cap = wp.static(ops.to_score)(cap)
        if not (score_cap >= 0.0):
            return Point(0.0), wp.inf, -1, -1
        state = State()
        state.limit = wp.min(score_cap, 3.4028234e38)
        state.slot = -1
        wp.static(walk)(tree, ctx, state)
        if state.failed:
            return Point(0.0), wp.inf, -1, -1
        if state.slot < 0:
            return Point(0.0), wp.inf, -1, 0
        point = wp.static(ops.finalize)(query, geometry, state.candidate)
        distance = wp.static(ops.to_distance)(state.limit)
        if not wp.isfinite(point) or not wp.isfinite(distance) or distance < 0.0:
            return Point(0.0), wp.inf, -1, -1
        return point, distance, _read_id(tree.prim_ids, state.slot), 1

    inputs = [("queries", wp.array(dtype=Query)), ("caps", wp.array(dtype=wp.float32))]
    outputs = [("out_point", wp.array(dtype=Point)), ("out_distance", wp.array(dtype=wp.float32)),
               ("out_id", wp.array(dtype=wp.int32)), ("out_status", wp.array(dtype=wp.int32))]
    body = ["p, d, index, status = wp.static(nearest)(read_queries(queries, i), read_caps(caps, i), tree, geometry)",
            "store_array(out_point, i, p)", "store_array(out_distance, i, d)", "store_array(out_id, i, index)", "store_array(out_status, i, status)"]
    return bind_query(NearestQuery, "nearest_kernel", primitive, inputs, outputs, body, {"nearest": nearest},
                       block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic,
                       device=nearest, ops=ops, components=(*components, ("output", "coordinates")),
                       native_providers=metric_native_providers(ops, predicate))
