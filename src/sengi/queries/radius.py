"""Exact score-threshold queries with static metric and result policies."""
from dataclasses import dataclass
from typing import Generic, TypeVar

import warp as wp
from warp.types import type_is_struct

from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI
from sengi.warp.contracts import make_struct
from sengi.warp.native import NativeHeaders
from sengi.warp.arrays import load_array
from sengi.warp.launch import ArrayQuery, BoundQuery, bind_device_query, bind_query, cache_query
from sengi.bvh.traversal.policy import make_traversal, make_traversal_state
from sengi.queries.nearest import prepare_nearest
from sengi.metrics.specialization import bind_metric, bind_predicate, metric_functions, metric_native_providers, resolve_metric


HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
QueryT = TypeVar("QueryT")
StateT = TypeVar("StateT")
ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class RadiusAccumulator(Generic[QueryT, ItemT, PointT, StateT, ResultT]):
    """Warp callbacks for a custom fixed-size result.

    ``initialize(query, score_limit)`` returns a state with ``limit``,
    ``failed``, ``stop`` and ``matched`` fields. ``update`` receives each qualifying item,
    closest point, score and external primitive ID; it may monotonically tighten the score limit or
    set ``stop``. ``finish(state)`` returns a Warp scalar/vector/struct value.
    """
    state_type: object
    initialize: wp.Function
    update: wp.Function
    finish: wp.Function
    native: NativeHeaders | None = None

    def __post_init__(self):
        if not type_is_struct(self.state_type):
            raise TypeError("accumulator state_type must be a decorated Warp struct")
        matched = self.state_type.vars.get("matched")
        if matched is None or matched.type != wp.bool:
            raise TypeError("accumulator state requires 'matched' boolean field")
        for callback in (self.initialize, self.update, self.finish):
            if not isinstance(callback, wp.Function):
                raise TypeError("accumulator callbacks must be decorated Warp functions")


@dataclass(frozen=True)
class RadiusReduction(BoundQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]):
    """Device-only reduction with a caller-defined result type."""
    ops: object
    mode: str


@dataclass(frozen=True)
class RadiusQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT]):
    ops: object
    mode: str

    def __call__(self, data, queries, radius):
        tree, geometry = data
        queries, caps, shape = prepare_nearest(self.ops, queries, radius)
        value, status = self.launch(tree, geometry, shape, queries, caps)
        return value.astype(bool) if self.mode == "any" else value, status


def bind(spec, metric=None, *, evaluate=None, lower_bound=None,
                predicate=None, mode="any", accumulator=None,
                stack_capacity=STACK_CAPACITY, block_dim=64,
                cache_bounds=None, packed_nodes=True, group_leaves=None):
    """Build an exact closed-radius any, count or custom accumulation query."""
    primitive = spec.primitive
    metric = resolve_metric(metric, evaluate, lower_bound, "radius.bind")
    if mode not in ("any", "count", "accumulate"):
        raise ValueError("mode must be 'any', 'count' or 'accumulate'")
    if (mode == "accumulate") != (accumulator is not None):
        raise TypeError("accumulator is required only for mode='accumulate'")
    if accumulator is not None and not isinstance(accumulator, RadiusAccumulator):
        raise TypeError("accumulator must be a RadiusAccumulator")
    ops = bind_metric(primitive, metric)
    predicate = bind_predicate(primitive, predicate, ops)
    hints = ops.traversal_hints
    cache_bounds = "radius" in hints.cached_bounds_for if cache_bounds is None else bool(cache_bounds)
    group_leaves = hints.grouped_leaves if group_leaves is None else bool(group_leaves)
    packed_nodes = bool(packed_nodes)
    return _make_radius(primitive, ops, predicate, mode, accumulator,
                        stack_capacity, block_dim, cache_bounds, packed_nodes,
                        group_leaves)


@cache_query
def _make_radius(primitive, ops, predicate, mode, accumulator, stack_capacity,
                 block_dim, cache_bounds, packed_nodes, group_leaves):
    if not 1 <= stack_capacity <= STACK_CAPACITY or not 1 <= block_dim <= 1024:
        raise ValueError("invalid stack capacity or block dimension")
    Query, Geometry = ops.query_type, primitive.data_type
    Context = make_struct("RadiusContext", {"query": Query, "geometry": Geometry,
                                           "initial": wp.float32})
    if mode == "accumulate":
        State = accumulator.state_type
    else:
        State = make_traversal_state("RadiusState", {"value": wp.int32})
    functions = metric_functions(primitive, ops, Context, State)
    accepts = None if predicate is None else predicate.accepts
    item_test = functions.item_test
    bounds, resume = functions.bounds, functions.resume

    load_item = accepts is not None or item_test is not None or mode == "accumulate"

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
                    if failed:
                        state.failed = True
                        return
                    if not admitted:
                        continue
                candidate, score = wp.static(ops.evaluate_item)(ctx.query, item, state.limit)
            else:
                candidate, score = wp.static(ops.evaluate)(ctx.query, ctx.geometry, slot, state.limit)
            if not wp.isfinite(score):
                state.failed = True
                return
            if score >= 0.0 and score <= state.limit:
                if wp.static(mode == "any"):
                    state.value = 1
                    state.stop = True
                    return
                elif wp.static(mode == "count"):
                    if state.value == 2147483647:
                        state.failed = True
                        return
                    state.value += 1
                else:
                    point = wp.static(ops.finalize)(ctx.query, ctx.geometry, candidate)
                    if not wp.isfinite(point):
                        state.failed = True
                        return
                    state.matched = True
                    index = load_array(tree.prim_ids, slot)
                    wp.static(accumulator.update)(ctx.query, item, point, score,
                                                  index, state)
                    if state.stop or state.failed:
                        return

    walk = make_traversal(Context, State, bounds, visit,
                          stack_capacity=stack_capacity, packed_nodes=packed_nodes,
                          cache_bounds=cache_bounds,
                          resume=None if cache_bounds else resume,
                          group_leaves=group_leaves)

    if mode == "accumulate":
        @wp.func
        def radius(query: Query, cap: float, tree: DeviceTree, geometry: Geometry):
            state = State()
            if not wp.static(ops.valid)(query) or not (cap >= 0.0):
                return wp.static(accumulator.finish)(state), -1
            score_cap = wp.static(ops.to_score)(cap)
            if not (score_cap >= 0.0):
                return wp.static(accumulator.finish)(state), -1
            state = wp.static(accumulator.initialize)(query, score_cap)
            state.limit = wp.min(score_cap, 3.4028234e38)
            state.matched = False
            ctx = Context(query, geometry, score_cap)
            wp.static(walk.device)(tree, ctx, state)
            if state.failed:
                return wp.static(accumulator.finish)(state), -1
            return wp.static(accumulator.finish)(state), wp.where(state.matched, 1, 0)
    else:
        @wp.func
        def radius(query: Query, cap: float, tree: DeviceTree, geometry: Geometry):
            if not wp.static(ops.valid)(query) or not (cap >= 0.0):
                return 0, -1
            score_cap = wp.static(ops.to_score)(cap)
            if not (score_cap >= 0.0):
                return 0, -1
            state = State()
            state.limit = wp.min(score_cap, 3.4028234e38)
            ctx = Context(query, geometry, score_cap)
            wp.static(walk.device)(tree, ctx, state)
            if state.failed:
                return 0, -1
            return state.value, wp.where(state.value > 0, 1, 0)

    components = (("node_access", "packed" if packed_nodes else "indexed"),
                  ("scheduling", "grouped" if group_leaves else "flat"),
                  ("deferred", "cached_bound" if cache_bounds else "recomputed_bound"),
                  ("selection", mode))
    native_providers = metric_native_providers(ops, predicate)
    if mode == "accumulate":
        return bind_device_query(RadiusReduction, primitive, block_dim,
                                 device=radius, abi=TRAVERSAL_ABI, ops=ops, mode=mode,
                                 components=components, native_providers=(*native_providers, accumulator))
    inputs = [("queries", wp.array(dtype=Query)), ("caps", wp.array(dtype=wp.float32))]
    outputs = [("out_value", wp.array(dtype=wp.int32)),
               ("out_status", wp.array(dtype=wp.int32))]
    body = ["value, status = wp.static(radius)(load_array(queries, i), load_array(caps, i), tree, geometry)",
            "store_array(out_value, i, value)", "store_array(out_status, i, status)"]
    return bind_query(RadiusQuery, "radius_kernel", primitive, inputs, outputs,
                      body, {"radius": radius}, block_dim, abi=TRAVERSAL_ABI, device=radius, ops=ops,
                      mode=mode, components=components,
                      native_providers=native_providers)
