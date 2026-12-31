"""Primitive-AABB overlap queries."""
from typing import Generic, TypeVar

import warp as wp

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.warp.launch import ArrayQuery, bind_query, cache_query
from sengi.geometry.boxes import boxes_overlap
from sengi.jax.ffi import flatten_vector_queries
from sengi.warp.contracts import make_struct
from sengi.bvh.traversal.scheduling import make_walk
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI


HostDataT = TypeVar("HostDataT")


class OverlapQuery(ArrayQuery, Generic[HostDataT]):
    def __call__(self, data, lower, upper, *, order=None):
        tree, geometry = data
        lower, shape = flatten_vector_queries(lower, self.primitive.space.dimension)
        upper, upper_shape = flatten_vector_queries(upper, self.primitive.space.dimension)
        if shape != upper_shape:
            raise ValueError("box lower and upper batch shapes must match")
        hit, status = self.launch(tree, geometry, shape, lower, upper, order=order)
        return hit.astype(bool), status


def bind(spec, *, arithmetic: Arithmetic = FP32, stack_capacity=STACK_CAPACITY, block_dim=256):
    arithmetic = normalize_arithmetic(arithmetic)
    return _make_overlap(spec.primitive, arithmetic, stack_capacity, block_dim)


@cache_query
def _make_overlap(primitive, arithmetic, stack_capacity, block_dim):
    if not 1 <= stack_capacity <= STACK_CAPACITY or not 1 <= block_dim <= 1024:
        raise ValueError("invalid stack capacity or block dimension")
    Vec, Geometry = primitive.space.point_type, primitive.data_type
    embed_point = primitive.space.embed_point
    Context = make_struct("OverlapContext", {"lower": wp.vec3, "upper": wp.vec3, "geometry": Geometry})
    State = make_struct("OverlapState", {"failed": bool, "stop": bool, "hit": int})

    @wp.func
    def bounds(ctx: Context, lo: wp.vec3, hi: wp.vec3, state: wp.ref[State]):
        return 0.0, boxes_overlap(ctx.lower, ctx.upper, lo, hi), False

    @wp.func
    def visit(ctx: Context, tree: DeviceTree, begin: int, end: int, state: wp.ref[State]):
        for slot in range(begin, end):
            item = wp.static(primitive.load)(ctx.geometry, slot)
            lo, hi = wp.static(primitive.bounds_of_item)(item)
            if boxes_overlap(ctx.lower, ctx.upper, lo, hi):
                state.hit = 1
                state.stop = True
                return
        return

    # Grouping increased 8K broad-phase times by 22% on Bunny and 30% on Armadillo.
    walk = make_walk(Context, State, bounds, visit, stack_capacity=stack_capacity, near_first=False, packed=True)

    @wp.func
    def overlaps(lower: Vec, upper: Vec, tree: DeviceTree, geometry: Geometry):
        if not wp.isfinite(lower) or not wp.isfinite(upper) or wp.max(lower-upper) > 0.0:
            return 0, -1
        lo = wp.static(embed_point)(lower)
        hi = wp.static(embed_point)(upper)
        state = State()
        wp.static(walk)(tree, Context(lo, hi, geometry), state)
        if state.failed:
            return 0, -1
        return state.hit, state.hit

    inputs = [("lower", wp.array(dtype=Vec)), ("upper", wp.array(dtype=Vec))]
    outputs = [("out_overlap", wp.array(dtype=wp.int32)), ("out_status", wp.array(dtype=wp.int32))]
    body = ["hit, status = wp.static(overlaps)(read_lower(lower, i), read_upper(upper, i), tree, geometry)",
            "store_array(out_overlap, i, hit)", "store_array(out_status, i, status)"]
    return bind_query(OverlapQuery, "overlap_kernel", primitive, inputs, outputs, body,
                      {"overlaps": overlaps}, block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic, device=overlaps,
                      components=(("intersection", "primitive_aabb"), ("scheduling", "flat")))
