"""Even-odd classification with half-open +X ray intersections."""

from dataclasses import dataclass
from typing import Generic, TypeVar

import warp as wp

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.geometry.scalars import NAN_HEADERS, quiet_nan
from sengi.warp.launch import ArrayQuery, bind_query, cache_query
from sengi.jax.ffi import flatten_vector_queries
from sengi.warp.contracts import make_struct, resolve_capability
from sengi.boundary.classification import CLASSIFICATION
from sengi.warp.arrays import array_reader
from sengi.bvh.traversal.scheduling import make_walk
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI


_read_id = array_reader(wp.int32)


HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
MetaT = TypeVar("MetaT")
HostMetaT = TypeVar("HostMetaT")


@dataclass(frozen=True)
class ClassifyQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, HostMetaT, MetaT]):
    policy: object
    metadata_host_type: type | None

    def __call__(self, boundary, points, *, order=None):
        if self.metadata_host_type is not None and not isinstance(boundary.core, self.metadata_host_type):
            raise TypeError(f"boundary core must be an instance of {self.metadata_host_type.__name__}")
        tree, geometry = boundary.data
        queries, shape = flatten_vector_queries(points, self.primitive.space.dimension)
        return self.launch(tree, geometry, shape, queries, order=order, metadata=(boundary.core,))


def bind(spec, policy=None, *, arithmetic: Arithmetic = FP32, metadata_host_type=None, stack_capacity=STACK_CAPACITY, block_dim=128):
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    policy = resolve_capability(primitive, CLASSIFICATION, policy, arithmetic=arithmetic)
    return _make_classify(primitive, arithmetic, policy, metadata_host_type, stack_capacity, block_dim)


@cache_query
def _make_classify(primitive, arithmetic, policy, metadata_host_type, stack_capacity, block_dim):
    if not 1 <= stack_capacity <= STACK_CAPACITY or not 1 <= block_dim <= 1024:
        raise ValueError("invalid stack capacity or block dimension")
    Vec, Geometry, Meta = primitive.space.point_type, primitive.data_type, policy.metadata_type
    Context = make_struct("ClassifyContext", {"point": Vec, "geometry": Geometry, "meta": Meta})
    State = make_struct("ClassifyState", {"limit": float, "failed": bool, "stop": bool,
                                     "parity": int, "contact": bool})
    positive_x_ray_overlaps_box = primitive.space.positive_x_ray_overlaps_box

    @wp.func
    def bounds(ctx: Context, lo: wp.vec3, hi: wp.vec3, state: wp.ref[State]):
        return 0.0, wp.static(positive_x_ray_overlaps_box)(ctx.point, lo, hi), False

    @wp.func
    def visit(ctx: Context, tree: DeviceTree, begin: int, end: int, state: wp.ref[State]):
        for slot in range(begin, end):
            event = wp.static(policy.event)(ctx.point, ctx.geometry, slot, _read_id(tree.prim_ids, slot), ctx.meta)
            if event < 0 or event > 2:
                state.failed = True
                return
            if event == 2:
                state.contact = True
                state.stop = True
                return
            state.parity = state.parity ^ event
        return

    walk = make_walk(Context, State, bounds, visit, stack_capacity=stack_capacity, near_first=False, packed=True)

    @wp.func
    def classify(point: Vec, tree: DeviceTree, geometry: Geometry, meta: Meta):
        if (not wp.isfinite(point) or wp.max(wp.abs(point)) >= 3.4028234e38
                or not wp.static(policy.valid)(meta)):
            return quiet_nan(), -1
        if tree.node_left.shape[0] == 0:
            return 1.0, 0
        ctx = Context(point, geometry, meta)
        state = State()
        state.limit = 0.0
        wp.static(walk)(tree, ctx, state)
        if state.failed:
            return quiet_nan(), -1
        return wp.where(state.contact, 0.0, wp.where(state.parity != 0, -1.0, 1.0)), 1

    inputs = [("queries", wp.array(dtype=Vec))]
    outputs = [("out_sign", wp.array(dtype=wp.float32)), ("out_status", wp.array(dtype=wp.int32))]
    body = ["sign, status = wp.static(classify)(read_queries(queries, i), tree, geometry, meta)",
            "store_array(out_sign, i, sign)", "store_array(out_status, i, status)"]
    return bind_query(ClassifyQuery, "classify_kernel", primitive, inputs, outputs, body,
                      {"classify": classify}, block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic, device=classify, groups=(("meta", Meta),), policy=policy,
                      metadata_host_type=metadata_host_type,
                      native_providers=(policy,), native_requirements=(NAN_HEADERS.to_build_options(),),
                      components=(("event", "policy"),))
