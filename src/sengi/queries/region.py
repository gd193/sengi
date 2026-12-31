"""Exact primitive versus closed-box queries with static intersection policies."""

from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

import warp as wp

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.util.headers import NativeHeaders, resolve_native_headers
from sengi.warp.contracts import CapabilityFamily, Capability, DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, make_struct, resolve_capability
from sengi.jax.ffi import flatten_vector_queries
from sengi.warp.launch import ArrayQuery, bind_query, cache_query
from sengi.geometry.boxes import boxes_overlap
from sengi.bvh.traversal.scheduling import make_walk
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI

HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
PointT = TypeVar("PointT")


@dataclass(frozen=True)
class RegionIntersectionPolicy(Generic[DeviceDataT]):
    """Static callback intersects(geometry, packed_slot, box_lower, box_upper)."""
    intersects: WarpFunction[[DeviceDataT, int, wp.vec3, wp.vec3], bool]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        if not isinstance(self.intersects, wp.Function):
            raise TypeError("intersection callback must be a decorated Warp function")


H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")


@runtime_checkable
class _HasRegion(Protocol):
    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[Any]]: ...


REGION = Capability(_HasRegion, lambda provider: provider.region, RegionIntersectionPolicy, specialized=True)


@runtime_checkable
class RegionDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P]):
    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[D]]: ...


class RegionPrimitive(PrimitiveSpec[H, D, I, P], RegionDevicePrimitive[D, I, P],
                       Protocol[H, D, I, P]):
    """Host-packable provider of region operations."""


@dataclass(frozen=True)
class RegionQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, PointT]):
    mode: str
    def __call__(self, data, lower, upper, *, order=None):
        tree, geometry = data
        lower, shape = flatten_vector_queries(lower, self.primitive.space.dimension)
        upper, other = flatten_vector_queries(upper, self.primitive.space.dimension)
        if shape != other:
            raise ValueError("box lower and upper batch shapes must match")
        result, status = self.launch(tree, geometry, shape, lower, upper, order=order)
        if self.mode == "any":
            result = result.astype(bool)
        return result, status


def bind(spec, policy: RegionIntersectionPolicy | None = None, *, arithmetic: Arithmetic = FP32, mode="any", count_limit=None,
                stack_capacity=STACK_CAPACITY, block_dim=256):
    """Count exact hits or test for any exact hit; a limit returns a saturated count."""
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    if mode not in ("any", "count"):
        raise ValueError("mode must be 'any' or 'count'")
    if count_limit is not None and (mode != "count" or type(count_limit) is not int or not 1 <= count_limit <= 2147483647):
        raise ValueError("count_limit requires count mode and a positive static int32 integer")
    policy = resolve_capability(primitive, REGION, policy, arithmetic=arithmetic)
    return _make_region(primitive, arithmetic, policy, mode, count_limit, stack_capacity, block_dim)


@cache_query
def _make_region(primitive, arithmetic, policy, mode, count_limit, stack_capacity, block_dim):
    if not 1 <= stack_capacity <= STACK_CAPACITY or not 1 <= block_dim <= 1024:
        raise ValueError("invalid stack capacity or block dimension")
    Vec, Geometry = primitive.space.point_type, primitive.data_type
    embed_point = primitive.space.embed_point
    Context = make_struct("RegionContext", {"lower": wp.vec3, "upper": wp.vec3, "geometry": Geometry})
    State = make_struct("RegionState", {"failed": bool, "stop": bool, "count": int})

    @wp.func
    def bounds(ctx: Context, lo: wp.vec3, hi: wp.vec3, state: wp.ref[State]):
        return 0.0, boxes_overlap(ctx.lower, ctx.upper, lo, hi), False

    @wp.func
    def visit(ctx: Context, tree: DeviceTree, begin: int, end: int, state: wp.ref[State]):
        for slot in range(begin, end):
            if wp.static(policy.intersects)(ctx.geometry, slot, ctx.lower, ctx.upper):
                state.count += 1
                if wp.static(mode == "any"):
                    state.stop = True
                    return
                if wp.static(count_limit is not None):
                    if state.count >= wp.static(count_limit if count_limit is not None else 0):
                        state.stop = True
                        return
        return

    # Node eligibility depends only on the fixed query box and node bounds.
    # An accepted child can resume from its saved metadata alone.
    # Grouping reduced exact any and count times on both 1.3M meshes at 131K and 1M.
    walk = make_walk(Context, State, bounds, visit, stack_capacity=stack_capacity,
                     near_first=False, packed=True, group_leaves=True)

    @wp.func
    def region(lower: Vec, upper: Vec, tree: DeviceTree, geometry: Geometry):
        if not wp.isfinite(lower) or not wp.isfinite(upper) or wp.max(lower - upper) > 0.0:
            return 0, -1
        lo = wp.static(embed_point)(lower)
        hi = wp.static(embed_point)(upper)
        state = State()
        wp.static(walk)(tree, Context(lo, hi, geometry), state)
        if state.failed:
            return 0, -1
        return state.count, 1

    inputs = [("lower", wp.array(dtype=Vec)), ("upper", wp.array(dtype=Vec))]
    outputs = [("out_result", wp.array(dtype=wp.int32)), ("out_status", wp.array(dtype=wp.int32))]
    body = ["result, status = wp.static(region)(read_lower(lower, i), read_upper(upper, i), tree, geometry)",
            "store_array(out_result, i, result)", "store_array(out_status, i, status)"]
    return bind_query(RegionQuery, "region_kernel", primitive, inputs, outputs, body,
                      {"region": region}, block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic, device=region, mode=mode,
                      native_providers=(policy,),
                      components=(("intersection", "exact_policy"), ("result", mode),
                                  ("deferred", "packed_metadata"), ("scheduling", "grouped")))
