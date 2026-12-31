"""Robin radius traversal and conservative callback policies."""
from dataclasses import dataclass
from typing import Generic, TypeVar

import jax.numpy as jnp
import warp as wp
from warp.types import type_is_struct

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.geometry.scalars import NAN_HEADERS, quiet_nan
from sengi.metrics.robin import (
    CoarseNode, CoefficientMeta, ConvertedScores, DataFeature, DataNode, FusedNode, RangeLeaf,
    ResumableFusedNode, RobinOps, bind_robin_metric,
)
from sengi.util.headers import native_record_providers
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI
from sengi.bvh.traversal.scheduling import make_walk
from sengi.metrics.nearest import Euclidean
from sengi.queries.nearest import prepare_nearest
from sengi.warp.arrays import array_reader
from sengi.warp.contracts import make_struct
from sengi.warp.launch import ArrayQuery, bind_query, cache_query


_read_bounds = array_reader(wp.vec2)


H = TypeVar("H")
ItemT = TypeVar("ItemT")
CH = TypeVar("CH")
Q = TypeVar("Q")
D = TypeVar("D")
CD = TypeVar("CD")
FH = TypeVar("FH")
FD = TypeVar("FD")


@dataclass(frozen=True)
class RobinQuery(ArrayQuery, Generic[H, D, ItemT, Q, CH, CD, FH, FD]):
    ops: object

    def __call__(self, metadata, queries, cap=jnp.inf, *, order=None):
        tree, geometry = metadata.data
        queries, caps, shape = prepare_nearest(self.ops, queries, cap)
        return self.launch(tree, geometry, shape, queries, caps, order=order,
                           metadata=(metadata.core, metadata.silhouette, metadata.coefficients))


def bind(spec, policy=None, metric=None, *, arithmetic: Arithmetic = FP32, core_host_type=None,
         feature_host_type=None, stack_capacity=STACK_CAPACITY, block_dim=64):
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    if policy is None:
        metric = Euclidean() if metric is None else metric
        ops = bind_robin_metric(primitive, metric, arithmetic)
    else:
        if metric is not None:
            raise TypeError("supply either a metric or bound RobinOps")
        if not isinstance(policy, RobinOps):
            raise TypeError("Robin radius requires a RobinOps record")
        ops = policy
    return _make_robin_radius(primitive, arithmetic, ops, stack_capacity, block_dim)


@cache_query
def _make_robin_radius(primitive, arithmetic, ops, stack_capacity, block_dim):
    if not 1 <= stack_capacity <= STACK_CAPACITY or not 1 <= block_dim <= 1024:
        raise ValueError("invalid stack capacity or block dimension")
    Core, Feature = ops.core_type, ops.feature_type
    if not type_is_struct(Core) or not type_is_struct(Feature):
        raise TypeError("Robin core and feature types must be decorated Warp structs")
    node_strategy, leaf_strategy, feature_strategy = ops.node, ops.leaf, ops.feature
    if isinstance(node_strategy, CoarseNode):
        coarse = node_strategy.bound
    elif isinstance(node_strategy, ResumableFusedNode):
        coarse = node_strategy.coarse.bound
    else:
        coarse = None
    offsets, counts, references = ops.references.offset_at, ops.references.count_at, ops.references.reference_at
    scores = ops.scores
    convert = isinstance(scores, ConvertedScores)
    Query, Geometry = ops.query_type, primitive.data_type
    Context = make_struct("RobinContext", {"query": Query, "geometry": Geometry, "core": Core,
                                       "feature": Feature, "coefficients": CoefficientMeta})
    State = make_struct("RobinState", {"limit": wp.float32, "failed": wp.bool, "stop": wp.bool})

    if isinstance(node_strategy, FusedNode):
        @wp.func
        def bounds(ctx: Context, tree: DeviceTree, node: int, lower: wp.vec3, upper: wp.vec3, state: wp.ref[State]):
            score, bound, skip, eligible = wp.static(node_strategy.visit)(ctx.query, tree, ctx.geometry,
                ctx.core, ctx.feature, ctx.coefficients, node, lower, upper, state.limit)
            state.failed = wp.where(bound >= 0.0, state.failed, True)
            state.limit = wp.min(state.limit, bound)
            return score, eligible, skip
    elif isinstance(node_strategy, DataNode):
        @wp.func
        def bounds(ctx: Context, tree: DeviceTree, node: int, lower: wp.vec3, upper: wp.vec3, state: wp.ref[State]):
            score = wp.static(node_strategy.refine)(ctx.query, tree, ctx.geometry,
                ctx.core, ctx.feature, ctx.coefficients, node)
            return score, score < wp.inf, False
    else:
        @wp.func
        def bounds(ctx: Context, tree: DeviceTree, node: int, lower: wp.vec3, upper: wp.vec3, state: wp.ref[State]):
            score = wp.static(coarse)(ctx.query, lower, upper, _read_bounds(ctx.coefficients.node_bounds, node))
            return score, score < wp.inf, False

    if isinstance(feature_strategy, DataFeature):
        @wp.func
        def feature_candidate(ctx: Context, tree: DeviceTree, node: int, index: int):
            return wp.static(feature_strategy.bound)(ctx.query, tree, ctx.geometry,
                ctx.core, ctx.feature, ctx.coefficients, node, index)
    else:
        @wp.func
        def feature_candidate(ctx: Context, tree: DeviceTree, node: int, index: int):
            a, b, n0, n1 = wp.static(feature_strategy.read)(ctx.feature, index)
            return wp.static(feature_strategy.bound)(ctx.query, a, b, n0, n1)

    if isinstance(leaf_strategy, RangeLeaf):
        @wp.func
        def visit_leaf(ctx: Context, begin: int, end: int, state: wp.ref[State]):
            candidate = wp.static(leaf_strategy.bound)(ctx.query, ctx.geometry, ctx.core,
                ctx.coefficients, begin, end-begin, state.limit)
            state.failed = wp.where(candidate >= 0.0, state.failed, True)
            state.limit = wp.min(state.limit, candidate)
    else:
        @wp.func
        def visit_leaf(ctx: Context, begin: int, end: int, state: wp.ref[State]):
            for slot in range(begin, end):
                candidate = wp.static(leaf_strategy.bound)(ctx.query, wp.static(primitive.load)(ctx.geometry, slot),
                    _read_bounds(ctx.coefficients.primitive_bounds, slot)[1])
                state.failed = wp.where(candidate >= 0.0, state.failed, True)
                state.limit = wp.min(state.limit, candidate)

    @wp.func
    def visit(ctx: Context, tree: DeviceTree, node: int, begin: int, end: int, skip: bool, state: wp.ref[State]):
        if not skip:
            offset = wp.static(offsets)(ctx.feature, node)
            for j in range(wp.static(counts)(ctx.feature, node)):
                index = wp.static(references)(ctx.feature, offset+j)
                candidate = wp.static(feature_candidate)(ctx, tree, node, index)
                state.failed = wp.where(candidate >= 0.0, state.failed, True)
                state.limit = wp.min(state.limit, candidate)
        wp.static(visit_leaf)(ctx, begin, end, state)
        state.stop = state.limit == 0.0
        return

    if coarse is not None:
        @wp.func
        def resume(ctx: Context, tree: DeviceTree, node: int, lower: wp.vec3, upper: wp.vec3):
            return wp.static(coarse)(ctx.query, lower, upper, _read_bounds(ctx.coefficients.node_bounds, node))
    else:
        @wp.func
        def resume(ctx: Context, tree: DeviceTree, node: int, lower: wp.vec3, upper: wp.vec3):
            return -wp.inf

    walk = make_walk(Context, State, bounds, visit, stack_capacity=stack_capacity, resume=resume)

    @wp.func
    def radius(query: Query, cap: float, tree: DeviceTree, geometry: Geometry,
               core: Core, feature: Feature, meta: CoefficientMeta):
        if not wp.static(ops.valid)(query) or not (cap >= 0.0):
            return quiet_nan(), -1
        if cap == 0.0 or tree.node_left.shape[0] == 0:
            return cap, 1
        ctx = Context()
        ctx.query = query
        ctx.geometry = geometry
        ctx.core = core
        ctx.feature = feature
        ctx.coefficients = meta
        cap_score = cap
        if wp.static(convert):
            cap_score = wp.static(scores.to_score)(cap)
        if cap_score != cap_score:
            return quiet_nan(), -1
        state = State()
        state.limit = cap_score
        wp.static(walk)(tree, ctx, state)
        if state.failed:
            return quiet_nan(), -1
        value = state.limit
        if wp.static(convert):
            # A score at the initial cap represents the caller's cap.
            # An approximate inverse conversion can round it downward.
            if value == cap_score:
                return cap, 1
            value = wp.static(scores.to_distance)(value)
        if not (value >= 0.0):
            return quiet_nan(), -1
        return wp.min(cap, value), 1

    inputs = [("queries", wp.array(dtype=Query)), ("caps", wp.array(dtype=wp.float32))]
    outputs = [("out_radius", wp.array(dtype=wp.float32)), ("out_status", wp.array(dtype=wp.int32))]
    body = ["value, status = wp.static(radius)(read_queries(queries, i), read_caps(caps, i), tree, geometry, core, feature, meta)",
            "store_array(out_radius, i, value)", "store_array(out_status, i, status)"]
    return bind_query(RobinQuery, "robin_radius_kernel", primitive, inputs, outputs, body, {"radius": radius},
        block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic,
        device=radius, ops=ops, native_providers=tuple(native_record_providers(ops)),
        native_requirements=(NAN_HEADERS.to_build_options(),),
        groups=(("core", Core), ("feature", Feature), ("meta", CoefficientMeta)),
        components=(("node", "visit" if isinstance(node_strategy, FusedNode) else
                     "data" if isinstance(node_strategy, DataNode) else "coarse"),
                    ("feature", "data" if isinstance(feature_strategy, DataFeature) else "geometry"),
                    ("leaf", "data" if isinstance(leaf_strategy, RangeLeaf) else "primitive")))
