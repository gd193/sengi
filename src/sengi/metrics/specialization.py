"""Host specialization of metric evaluation and traversal callbacks."""
from dataclasses import dataclass, replace
from functools import lru_cache
from threading import RLock
from typing import Any, TypeVar

import warp as wp

from sengi.util.precision import Arithmetic
from sengi.metrics.nearest import Euclidean, Metric, MetricOps, NearestCallbacks, Predicate, PredicateContext
from sengi.bvh.device_tree import DeviceTree
from sengi.warp.contracts import TraversalHints
from sengi.util.headers import (
    NativeHeaderProvider, NativeHeaders, merge_native_headers, native_record_providers, resolve_native_headers,
)


PrimitiveT = TypeVar("PrimitiveT")


@dataclass(frozen=True)
class MetricFunctions:
    item_test: wp.Function | None
    bounds: wp.Function
    resume: wp.Function


def resolve_metric(metric, evaluate, lower_bound, query_name):
    if metric is not None:
        if evaluate is not None or lower_bound is not None:
            raise TypeError(f"{query_name} accepts either metric or evaluate/lower_bound callbacks, not both")
        if not isinstance(metric, Metric) or not callable(metric.bind):
            raise TypeError(f"{query_name} metric must implement Metric.bind and declare a native attribute")
        return metric
    if evaluate is None and lower_bound is None:
        return Euclidean()
    if evaluate is None or lower_bound is None:
        raise TypeError(f"{query_name} requires both evaluate and lower_bound callbacks")
    return NearestCallbacks(evaluate, lower_bound)


_BIND_LOCK = RLock()


def bind_metric(primitive: PrimitiveT, metric: Metric[PrimitiveT, Any, Any, Any, Any, Any],
                arithmetic: Arithmetic
                ) -> MetricOps[Any, Any, Any, Any, Any]:
    """Bind each primitive and metric pair once, also under concurrent first binds."""
    with _BIND_LOCK:
        return _bind_metric(primitive, metric, arithmetic)


@lru_cache(maxsize=None)
def _bind_metric(primitive, metric, arithmetic):
    ops = metric.bind(primitive, arithmetic)
    if not isinstance(ops, MetricOps):
        raise TypeError("Metric.bind must return MetricOps")
    if not isinstance(ops.traversal_hints, TraversalHints):
        raise TypeError("MetricOps.traversal_hints must be a TraversalHints record")
    native = resolve_native_headers(metric)
    ops_native = resolve_native_headers(ops)
    if native is None or native == ops_native:
        return ops
    return replace(ops, native=merge_native_headers(ops_native, native))


@dataclass(frozen=True)
class BoundPredicate:
    """The item predicate callback and its complete native requirements."""

    accepts: wp.Function
    native: NativeHeaders | None


def bind_predicate(primitive, predicate, ops, arithmetic):
    if predicate is None or isinstance(predicate, BoundPredicate):
        return predicate
    context = PredicateContext(ops.query_type, ops.viewpoint)
    with _BIND_LOCK:
        return _bind_predicate(primitive, predicate, context, arithmetic)


@lru_cache(maxsize=None)
def _bind_predicate(primitive, predicate, context, arithmetic):
    if isinstance(predicate, wp.Function):
        accepts = predicate
        native = None
    else:
        if not isinstance(predicate, Predicate) or not callable(predicate.bind):
            raise TypeError("predicate must be a decorated Warp function or implement Predicate.bind "
                            "and declare a native attribute")
        accepts = predicate.bind(primitive, context, arithmetic)
        if not isinstance(accepts, wp.Function):
            raise TypeError("Predicate.bind must return a decorated Warp function")
        native = resolve_native_headers(predicate)
    if isinstance(accepts, NativeHeaderProvider):
        callback_native = resolve_native_headers(accepts)
        native = merge_native_headers(native, callback_native)
    return BoundPredicate(accepts, native)


def metric_native_providers(ops: MetricOps[Any, Any, Any, Any, Any],
                            predicate: BoundPredicate | None) -> tuple[NativeHeaderProvider, ...]:
    providers = tuple(native_record_providers(ops))
    return providers if predicate is None else (*providers, predicate)


def _node_stage(Query, Geometry, previous, test, refine):
    # Each callback has a direct static reference so Warp fingerprints it
    # even when two compositions have the same number of stages.
    @wp.func
    def test_node(query: Query, tree: DeviceTree, geometry: Geometry, node: int,
                  limit: float, coarse: float):
        score = coarse
        eligible = True
        if wp.static(previous is not None):
            score, eligible = wp.static(previous)(query, tree, geometry, node, limit, coarse)
        if eligible:
            if wp.static(refine):
                refined = wp.static(test)(query, tree, geometry, node)
                score = wp.where(refined != refined, refined, wp.max(score, refined))
                eligible = score <= limit
            else:
                eligible = wp.static(test)(query, tree, geometry, node)
        return score, eligible

    return test_node


@lru_cache(maxsize=None)
def metric_functions(primitive, ops, Context, State):
    node_bound = ops.node_bound
    Query, Geometry = ops.query_type, primitive.data_type
    node_test = None
    for stage in ops.node_filters:
        node_test = _node_stage(Query, Geometry, node_test, stage.accepts, False)
    for stage in ops.node_refinements:
        node_test = _node_stage(Query, Geometry, node_test, stage.bound, True)

    @wp.func
    def bounds(ctx: Context, tree: DeviceTree, node: int, lower: wp.vec3,
               upper: wp.vec3, state: wp.ref[State]):
        score = wp.static(node_bound)(ctx.query, lower, upper)
        eligible = score <= state.limit
        if wp.static(node_test is None):
            if node == 0 and score == wp.inf and ctx.initial > state.limit:
                state.failed = True
        else:
            if eligible:
                score, eligible = wp.static(node_test)(ctx.query, tree, ctx.geometry, node, state.limit, score)
        return score, eligible, False

    @wp.func
    def resume(ctx: Context, tree: DeviceTree, node: int, lower: wp.vec3, upper: wp.vec3):
        return wp.static(node_bound)(ctx.query, lower, upper)

    item_test = None
    if ops.item_cull:
        cull_limit = ops.item_cull[0].limit
        Item = primitive.item_type

        @wp.func
        def test_item(query: Query, item: Item, limit: float):
            lo, hi = wp.static(primitive.bounds_of_item)(item)
            bound = wp.static(node_bound)(query, lo, hi)
            return bound <= wp.static(cull_limit)(query, limit), bound != bound

        item_test = test_item

    return MetricFunctions(item_test, bounds, resume)
