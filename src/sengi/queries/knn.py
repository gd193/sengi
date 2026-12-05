"""Fused generic k-nearest queries with fixed-capacity candidate storage."""
from dataclasses import dataclass
from functools import lru_cache, partial
from operator import index
from typing import Generic, TypeVar

import jax.numpy as jnp
import warp as wp

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.warp.launch import ArrayQuery, BoundQuery, bind_device_query, bind_query, cache_query
from sengi.queries.nearest import prepare_nearest
from sengi.metrics.specialization import (
    bind_metric, bind_predicate, metric_functions, metric_native_providers, resolve_metric,
)
from sengi.queries.results import ResolvedResultBuilder, resolve_result
from sengi.queries.candidates import candidate_functions
from sengi.queries.output import id_writer, selected_result_writer
from sengi.warp.arrays import array_reader
from sengi.bvh.traversal.scheduling import make_walk
from sengi.warp.contracts import make_struct
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI


_read_id = array_reader(wp.int32)


HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
QueryT = TypeVar("QueryT")
ResultT = TypeVar("ResultT")

@dataclass(frozen=True)
class KnnQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT]):
    ops: object
    k: int
    return_points: bool

    def __call__(self, data, queries, max_distance=jnp.inf):
        tree, geometry = data
        queries, cap, shape = prepare_nearest(self.ops, queries, max_distance)
        return self.launch(tree, geometry, shape, queries, cap,
                           output_shapes=((self.k,), (self.k,), (), ()))


@dataclass(frozen=True)
class SelectedKnnQuery(BoundQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]):
    """Device-only query with a statically typed caller-owned result."""
    ops: object
    result_policy: ResolvedResultBuilder[QueryT, ItemT, PointT, ResultT]
    k: int


def validate_batch_size(rows: int, k: int) -> None:
    """Check the Warp row dimension and largest flat output offset before launch."""
    rows, k = index(rows), index(k)
    if not 1 <= k < 2**31:
        raise ValueError("k must fit a positive signed 32-bit integer")
    if not 0 <= rows < 2**31 or rows * k > 2**31:
        raise ValueError(f"kNN batch of {rows} rows with k={k} exceeds signed 32-bit indexing. "
                         "Split the queries into smaller batches.")


def bind(spec, k, metric=None, *, arithmetic: Arithmetic = FP32, evaluate=None, lower_bound=None, predicate=None,
             stack_capacity=STACK_CAPACITY, block_dim=64, cache_bounds=None,
             packed_nodes=True, group_leaves=None, return_points=False, result_policy=None):
    """Specialize a fused k-nearest query using a metric or two static Warp callbacks.

    Callback scores and ``max_distance`` caps share units without conversion.
    ``evaluate(query, item)`` returns a point and a finite nonnegative score;
    ``lower_bound(query, box_lower, box_upper)`` must conservatively bound that
    score, including float32 rounding. Box endpoints are always ``wp.vec3``.
    Queries use the policy query shape. Results are (scores_or_distances, ids,
    count, status), ordered by internal score. Equal scores can return any tied
    IDs. Missing entries have +inf/-1 padding. Failed rows are cleared.
    k is a positive Python int.
    With return_points=True, coordinates replace IDs and use zero padding.
    """
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be a positive static Python int")
    validate_batch_size(1, k)
    if not isinstance(return_points, bool):
        raise TypeError("return_points must be a static Python bool")
    if result_policy is not None and return_points:
        raise ValueError("result_policy and return_points are mutually exclusive")
    metric = resolve_metric(metric, evaluate, lower_bound, "knn.bind")
    ops = bind_metric(primitive, metric, arithmetic)
    predicate = bind_predicate(primitive, predicate, ops, arithmetic)
    hints = ops.traversal_hints
    cache_bounds = "knn" in hints.cached_bounds_for if cache_bounds is None else bool(cache_bounds)
    group_leaves = hints.grouped_leaves if group_leaves is None else bool(group_leaves)
    packed_nodes = bool(packed_nodes)
    if result_policy is not None:
        result_policy = resolve_result(result_policy, primitive)
    return _make_knn(primitive, arithmetic, k, ops, predicate=predicate,
                     stack_capacity=stack_capacity, block_dim=block_dim,
                     cache_bounds=cache_bounds, packed_nodes=packed_nodes,
                     group_leaves=group_leaves, return_points=return_points,
                     result_policy=result_policy)


@lru_cache(maxsize=None)
def _payload_type(fields):
    return make_struct("KnnPayload", dict(fields))


@cache_query
def _make_knn(primitive, arithmetic, k, ops, *, predicate=None,
              stack_capacity=STACK_CAPACITY, block_dim=64, cache_bounds=True,
              packed_nodes=True, group_leaves=False, return_points=False,
              result_policy=None):
    if not 1 <= stack_capacity <= STACK_CAPACITY or not 1 <= block_dim <= 1024:
        raise ValueError("invalid stack capacity or block dimension")
    Query, Geometry = ops.query_type, primitive.data_type
    Point = primitive.space.point_type
    selected = return_points or result_policy is not None
    retain_item = result_policy is not None and result_policy.consumes_item
    if selected:
        fields = {"candidate": ops.candidate_type}
        if retain_item:
            fields["item"] = primitive.item_type
        Payload = _payload_type(tuple(fields.items()))
        candidates = candidate_functions(k, Payload)
    else:
        candidates = candidate_functions(k)
    Candidates = candidates.storage
    add, limit, sort, get_count = candidates.add, candidates.limit, candidates.sort, candidates.count
    Output = result_policy.result_type if result_policy is not None else Point if return_points else wp.int32
    Context = make_struct("KnnContext", {"query": Query, "geometry": Geometry, "initial": wp.float32})
    State = make_struct("KnnState", {"limit": wp.float32, "failed": wp.bool, "stop": wp.bool,
                                 "candidates": Candidates})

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
            if not wp.isfinite(score):
                state.failed = True
                return
            if score >= 0.0 and score <= state.limit:
                index = _read_id(tree.prim_ids, slot)
                if wp.static(selected):
                    payload = Payload()
                    payload.candidate = candidate
                    if wp.static(retain_item):
                        payload.item = item
                    wp.static(add)(state.candidates, score, index, payload)
                else:
                    wp.static(add)(state.candidates, score, index)
                state.limit = wp.static(limit)(state.candidates, state.limit)

    walk = make_walk(Context, State, bounds, visit, stack_capacity=stack_capacity,
                     packed_nodes=packed_nodes, resume=None if cache_bounds else resume,
                     group_leaves=group_leaves)

    if selected:
        emit = selected_result_writer(primitive, ops, candidates, State, Payload, k,
                                      result_policy)
    else:
        emit = id_writer(ops, candidates, State, k)

    @wp.func
    def knn(query: Query, cap: float, tree: DeviceTree, geometry: Geometry,
            out_score: wp.array2d(dtype=wp.float32), out_id: wp.array2d(dtype=Output), row: int):
        ctx = Context()
        ctx.query = query
        ctx.geometry = geometry
        ctx.initial = wp.static(ops.to_score)(cap)
        state = State()
        state.limit = wp.min(ctx.initial, 3.4028234e38)
        if not wp.static(ops.valid)(query) or not (cap >= 0.0) or not (ctx.initial >= 0.0):
            state.failed = True
        else:
            wp.static(walk)(tree, ctx, state)
        count = wp.static(get_count)(state.candidates)
        if not state.failed:
            wp.static(sort)(state.candidates)
        if state.failed:
            count = 0
        if wp.static(selected):
            return wp.static(emit)(query, geometry, state, count, out_score, out_id, row)
        else:
            return wp.static(emit)(state, count, out_score, out_id, row)

    components = (("node_access", "packed" if packed_nodes else "indexed"),
                  ("scheduling", "grouped" if group_leaves else "flat"),
                  ("deferred", "cached_bound" if cache_bounds else "recomputed_bound"),
                  ("selection", "unrolled" if candidates.small else "heap"),
                  ("output", "custom_struct" if result_policy is not None else "coordinates" if return_points else "ids"))
    native_requirements = (candidates.build_options,)
    if result_policy is not None:
        return bind_device_query(SelectedKnnQuery, primitive, block_dim,
                                 device=knn, abi=TRAVERSAL_ABI, arithmetic=arithmetic,
                                 ops=ops, k=k, result_policy=result_policy,
                                 components=components,
                                 native_providers=(*metric_native_providers(ops, predicate), result_policy),
                                 native_requirements=native_requirements)

    inputs = [("queries", wp.array(dtype=Query)), ("caps", wp.array(dtype=wp.float32))]
    outputs = [("out_score", wp.array2d(dtype=wp.float32)), ("out_id", wp.array2d(dtype=Output)),
               ("out_count", wp.array(dtype=wp.int32)), ("out_status", wp.array(dtype=wp.int32))]
    body = ["count, status = wp.static(knn)(read_queries(queries, i), read_caps(caps, i), tree, geometry, out_score, out_id, i)",
            "store_array(out_count, i, count)", "store_array(out_status, i, status)"]
    return bind_query(KnnQuery, "knn_kernel", primitive, inputs, outputs, body, {"knn": knn},
                      block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic, device=knn, check_batch=partial(validate_batch_size, k=k),
                      ops=ops, k=k, return_points=return_points, components=components,
                      native_providers=metric_native_providers(ops, predicate),
                      native_requirements=native_requirements)
