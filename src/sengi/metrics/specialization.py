"""Host specialization of metric evaluation and traversal callbacks."""
from dataclasses import dataclass
from functools import lru_cache

import warp as wp

from sengi.metrics.nearest import Euclidean, NearestCallbacks, PredicateContext
from sengi.bvh.device_tree import DeviceTree


@dataclass(frozen=True)
class MetricFunctions:
    accepts: wp.Function | None
    item_test: wp.Function | None
    bounds: wp.Function
    resume: wp.Function


def resolve_metric(metric, evaluate, lower_bound, query_name):
    if metric is not None:
        if evaluate is not None or lower_bound is not None:
            raise TypeError(f"{query_name} accepts either metric or evaluate/lower_bound callbacks, not both")
        return metric
    if evaluate is None and lower_bound is None:
        return Euclidean()
    if evaluate is None or lower_bound is None:
        raise TypeError(f"{query_name} requires both evaluate and lower_bound callbacks")
    return NearestCallbacks(evaluate, lower_bound)


@lru_cache(maxsize=None)
def bind_metric(primitive, metric):
    return metric.bind(primitive)


def metric_native_providers(ops):
    return (ops, *ops.node_filters, *ops.node_refinements)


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
def metric_functions(primitive, ops, predicate, Context, State):
    accepts = predicate
    if predicate is not None and not isinstance(predicate, wp.Function):
        accepts = predicate.bind(primitive, PredicateContext(ops.query_type, ops.viewpoint))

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

    return MetricFunctions(accepts, item_test, bounds, resume)
