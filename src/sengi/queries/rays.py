"""Ray queries using the shared BVH walker."""
from dataclasses import dataclass
from operator import index
from typing import Any, Generic, TypeVar

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import warp as wp
from warp.types import type_size_in_bytes, types_equal

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.queries.domain import RAY, RAY_ITERATOR, RayIteratorOps
from sengi.warp.launch import ArrayQuery, bind_query, cache_query
from sengi.jax.ffi import flatten_vector_queries
from sengi.warp.contracts import BoxIntersect, DirectRayBox, PreparedRayBox, Ray, WarpType, make_struct, resolve_capability, resolve_traversal_hints
from sengi.warp.arrays import array_reader, store_array, store_flat, validate_device_array
from sengi.bvh.traversal.scheduling import make_walk
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI


_read_id = array_reader(wp.int32)


HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
ModeT = TypeVar("ModeT", bound=str)
SlabsT = TypeVar("SlabsT")


def validate_all_hit_outputs(
    times: wp.array, faces: wp.array, counts: wp.array, statuses: wp.array, *, device: wp.DeviceLike
) -> None:
    """Check all-hit output types, disjoint storage, launch device and hit buffer extents."""
    device = wp.get_device(device)
    ranges = []
    for array, name, dtype, ndim in (
        (times, "times", wp.float32, 2),
        (faces, "faces", wp.int32, 2),
        (counts, "counts", wp.int32, 1),
        (statuses, "statuses", wp.int32, 1),
    ):
        validate_device_array(array, name, device=device)
        if array.ndim != ndim or not types_equal(array.dtype, dtype):
            raise ValueError(f"{name} must be a {ndim}D Warp array of {dtype.__name__}")
        if array.size:
            ranges.append((array.ptr, array.ptr + array.size * type_size_in_bytes(dtype), name))
    if times.shape != faces.shape:
        raise ValueError("times and faces must have the same (rows, capacity) shape")
    ranges.sort()
    for (_, end, name), (start, _, next_name) in zip(ranges, ranges[1:]):
        if end > start:
            raise ValueError(f"{name} and {next_name} output storage must be disjoint")


def _prepare_ray_queries(
    origin: ArrayLike, direction: ArrayLike, minimum: ArrayLike, maximum: ArrayLike,
    dimension: int, exclude_face: ArrayLike | None = None,
) -> tuple[tuple[jax.Array, ...], tuple[int, ...]]:
    """Flatten ray vectors and broadcast interval bounds and optional excluded IDs."""
    origins, shape = flatten_vector_queries(origin, dimension)
    directions, dshape = flatten_vector_queries(direction, dimension)
    if shape != dshape:
        raise ValueError("ray_origin and ray_direction batch shapes must match")
    bounds = tuple(jnp.broadcast_to(jnp.asarray(v, jnp.float32), shape).reshape((-1,))
                   for v in (minimum, maximum))
    args = (origins, directions, *bounds)
    if exclude_face is None:
        return args, shape

    face = jnp.asarray(exclude_face)
    if not jnp.issubdtype(face.dtype, jnp.integer):
        raise TypeError("exclude_face must contain integer face IDs")
    face32 = face.astype(jnp.int32)
    min_face = 0 if jnp.issubdtype(face.dtype, jnp.unsignedinteger) else -1
    face = jnp.where((face32 >= min_face) & (face32.astype(face.dtype) == face), face32, -2)
    return (*args, jnp.broadcast_to(face, shape).reshape((-1,))), shape


@dataclass(frozen=True)
class RayQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, ModeT]):
    mode: str
    exclusion: bool

    def __call__(self, data, origin, direction, max_t=jnp.inf, *,
                 min_t=0.0, exclude_face=None, max_hits=None):
        tree, geometry = data
        if exclude_face is not None and not self.exclusion:
            raise ValueError("construct this ray query with exclude=True")
        if self.exclusion and exclude_face is None:
            exclude_face = -1
        args, shape = _prepare_ray_queries(origin, direction, min_t, max_t,
                                           self.primitive.space.dimension, exclude_face)
        shapes = None
        if self.mode == "all":
            max_hits = index(max_hits)
            if not 1 <= max_hits < 2**31:
                raise ValueError("max_hits must be a positive static int32 capacity")
            shapes = ((max_hits,), (max_hits,), (), ())
        elif max_hits is not None:
            raise ValueError("max_hits requires an all-hit query")
        result = self.launch(tree, geometry, shape, *args, output_shapes=shapes)
        if self.mode == "first":
            return result[0], result[1], result[2].astype(jnp.bool_), result[3]
        if self.mode == "any":
            return result[0].astype(jnp.bool_), result[1]
        return result


def bind(spec, mode="first", *, arithmetic: Arithmetic = FP32, ops=None, exclude=False,
                   stack_capacity=STACK_CAPACITY, block_dim=128, group_leaves=None):
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    if mode not in ("first", "any", "count", "all"):
        raise ValueError("ray mode must be first, any, count, or all")
    if mode in ("first", "any"):
        ops = resolve_capability(primitive, RAY, ops, arithmetic=arithmetic, alternative=RAY_ITERATOR)
    else:
        ops = resolve_capability(primitive, RAY_ITERATOR, ops, arithmetic=arithmetic, alternative=RAY)
    if group_leaves is None:
        group_leaves = mode == "first" and resolve_traversal_hints(primitive).grouped_leaves
    return _make_ray_query(primitive, arithmetic, mode, ops, exclude, stack_capacity, block_dim,
                           bool(group_leaves))


@cache_query
def _make_ray_query(primitive, arithmetic, mode, ops, exclude, stack_capacity, block_dim, group_leaves):
    if not 1 <= stack_capacity <= STACK_CAPACITY or not 1 <= block_dim <= 1024:
        raise ValueError("invalid stack capacity or block dimension")
    exclusion, half_open = exclude or mode in ("count", "all"), mode in ("count", "all")
    store_times = mode in ("first", "all")
    space = primitive.space
    Vec, Geometry = space.point_type, primitive.data_type
    ray_box = space.forward_ray_box if mode == "first" else space.ray_box
    prepare_ray, valid_ray = space.prepare_ray, space.valid_ray
    fields = {"ray": Ray, "minimum": wp.float32, "excluded": wp.int32, "geometry": Geometry, "qi": wp.int32}
    if mode == "all":
        fields.update(times=wp.array2d(dtype=wp.float32), faces=wp.array2d(dtype=wp.int32))
    state_fields = {"limit": wp.float32, "failed": wp.bool, "stop": wp.bool,
                    "count": wp.int32, "index": wp.int32}
    State = make_struct("RayState", state_fields)

    def make_ray_walk(Context):
        # Resolve the accumulation rule and intersection capability in Python.  Each
        # generated visit function has one intersection algorithm and one emitter.
        if mode == "any":
            @wp.func
            def emit(ctx: Context, state: wp.ref[State], hit: wp.vec2, face: int):
                state.count = 1
                state.stop = True
        elif mode == "first":
            @wp.func
            def emit(ctx: Context, state: wp.ref[State], hit: wp.vec2, face: int):
                if hit[0] < state.limit or state.index < 0:
                    state.limit = hit[0]
                    state.index = face
        elif mode == "all":
            @wp.func
            def emit(ctx: Context, state: wp.ref[State], hit: wp.vec2, face: int):
                if state.count < ctx.times.shape[1]:
                    store_flat(ctx.times.ptr, wp.int64(ctx.qi)*wp.int64(ctx.times.shape[1])+wp.int64(state.count), hit[0])
                    store_flat(ctx.faces.ptr, wp.int64(ctx.qi)*wp.int64(ctx.faces.shape[1])+wp.int64(state.count), face)
                state.count += 1
        else:
            @wp.func
            def emit(ctx: Context, state: wp.ref[State], hit: wp.vec2, face: int):
                state.count += 1

        if isinstance(ops, RayIteratorOps):
            Iterator = ops.state_type
            @wp.func
            def visit(ctx: Context, tree: DeviceTree, begin: int, end: int, state: wp.ref[State]):
                for slot in range(begin, end):
                    face = _read_id(tree.prim_ids, slot)
                    if wp.static(exclusion):
                        if face == ctx.excluded:
                            continue
                    if wp.static(wp.types.type_is_scalar(Iterator)):
                        iterator = Iterator(0)
                    else:
                        iterator = Iterator()
                    while True:
                        iterator, t, flag = wp.static(ops.next_hit)(ctx.ray, ctx.minimum, state.limit,
                            ctx.geometry, slot, iterator, wp.static(half_open), wp.static(store_times))
                        if flag == 0:
                            break
                        if flag < 0:
                            state.failed = True
                            return
                        wp.static(emit)(ctx, state, wp.vec2(t, wp.float32(flag)), face)
                        if state.stop:
                            return
                return
        else:
            @wp.func
            def visit(ctx: Context, tree: DeviceTree, begin: int, end: int, state: wp.ref[State]):
                for slot in range(begin, end):
                    face = _read_id(tree.prim_ids, slot)
                    if wp.static(exclusion):
                        if face == ctx.excluded:
                            continue
                    hit = wp.static(ops.intersect)(ctx.ray, ctx.minimum, state.limit, ctx.geometry,
                                                   slot, wp.static(half_open), wp.static(store_times))
                    if hit[1] < 0.0:
                        state.failed = True
                        return
                    if hit[1] > 0.0:
                        wp.static(emit)(ctx, state, hit, face)
                        if state.stop:
                            return
                return

        def build(box_test):
            return make_walk(Context, State, box_test, visit, stack_capacity=stack_capacity,
                             near_first=mode in ("first", "any"), packed=True,
                             test_root=half_open, group_leaves=group_leaves)

        return build

    def interval_bounds(Context, intersect_box: BoxIntersect):
        @wp.func
        def bounds(ctx: Context, lower: wp.vec3, upper: wp.vec3, state: wp.ref[State]):
            hit = wp.static(intersect_box)(ctx.ray, lower, upper, ctx.minimum, state.limit)
            return hit[0], hit[1] > 0.0, False

        return bounds

    class WalkBinder:
        def direct(self, strategy: DirectRayBox) -> tuple[WarpType[Any], wp.Function]:
            Context = make_struct("RayContext", fields)
            return Context, make_ray_walk(Context)(interval_bounds(Context, strategy.intersect))

        def prepared(self, strategy: PreparedRayBox[SlabsT]) -> tuple[WarpType[Any], wp.Function]:
            Context = make_struct("RayContext", {**fields, "inverse": strategy.slab_type})
            build = make_ray_walk(Context)
            walk = build(interval_bounds(Context, strategy.fallback))
            intersect_box = strategy.intersect
            prepare = strategy.prepare
            needs_fallback = strategy.needs_fallback

            @wp.func
            def first_bounds(ctx: Context, lower: wp.vec3, upper: wp.vec3, state: wp.ref[State]):
                hit = wp.static(intersect_box)(ctx.ray, ctx.inverse, lower, upper, ctx.minimum, state.limit)
                return hit[0], hit[1] > 0.0, False

            first_walk = build(first_bounds)

            @wp.func
            def dispatch(tree: DeviceTree, ctx: Context, state: wp.ref[State]):
                ctx.inverse = wp.static(prepare)(ctx.ray)
                # A tiny nonzero component needs division-based slabs for the entire ray.
                if wp.static(needs_fallback)(ctx.inverse):
                    wp.static(walk)(tree, ctx, state)
                else:
                    wp.static(first_walk)(tree, ctx, state)

            return Context, dispatch

    Context, walk = ray_box.bind(WalkBinder())

    @wp.func
    def ray_query(qi: int, origin: Vec, direction: Vec, minimum: float, maximum: float,
                  excluded: int, tree: DeviceTree, geometry: Geometry,
                  times: Any, faces: Any, out_count: Any, out_status: Any):
        store_array(out_count, qi, 0)
        store_array(out_status, qi, 0)
        if wp.static(mode == "first"):
            store_array(times, qi, maximum)
            store_array(faces, qi, -1)
        if wp.static(mode == "all"):
            for j in range(times.shape[1]):
                store_flat(times.ptr, wp.int64(qi)*wp.int64(times.shape[1])+wp.int64(j), wp.inf)
                store_flat(faces.ptr, wp.int64(qi)*wp.int64(faces.shape[1])+wp.int64(j), -1)
        valid = wp.static(valid_ray)(origin, direction, minimum, maximum, excluded,
                          tree.prim_ids.shape[0], wp.static(half_open), wp.static(exclusion))
        state = State()
        state.limit = maximum
        state.index = -1
        if valid:
            ctx = Context()
            ctx.ray = wp.static(prepare_ray)(origin, direction)
            ctx.minimum = minimum
            ctx.excluded = excluded
            ctx.geometry = geometry
            ctx.qi = qi
            if wp.static(mode == "all"):
                ctx.times = times
                ctx.faces = faces
            wp.static(walk)(tree, ctx, state)
        else:
            state.failed = True
        if state.failed:
            store_array(out_status, qi, -1)
            if wp.static(half_open):
                store_array(out_count, qi, -1)
            if wp.static(mode == "all"):
                for j in range(times.shape[1]):
                    store_flat(times.ptr, wp.int64(qi)*wp.int64(times.shape[1])+wp.int64(j), wp.inf)
                    store_flat(faces.ptr, wp.int64(qi)*wp.int64(faces.shape[1])+wp.int64(j), -1)
        else:
            if wp.static(mode == "first"):
                if state.index >= 0:
                    store_array(times, qi, state.limit)
                    store_array(faces, qi, state.index)
                    state.count = 1
            store_array(out_count, qi, state.count)
            store_array(out_status, qi, wp.int32(state.count > 0))
            if wp.static(mode == "all"):
                if state.count > times.shape[1]:
                    store_array(out_status, qi, -2)

    if store_times:
        Times = wp.array2d(dtype=wp.float32) if mode == "all" else wp.array(dtype=wp.float32)
        Faces = wp.array2d(dtype=wp.int32) if mode == "all" else wp.array(dtype=wp.int32)

        @wp.func
        def device(origin: Vec, direction: Vec, minimum: float, maximum: float,
                   excluded: int, tree: DeviceTree, geometry: Geometry,
                   times: Times, faces: Faces, counts: wp.array(dtype=wp.int32),
                   statuses: wp.array(dtype=wp.int32), row: int):
            wp.static(ray_query)(row, origin, direction, minimum, maximum, excluded,
                                 tree, geometry, times, faces, counts, statuses)
    else:
        @wp.func
        def device(origin: Vec, direction: Vec, minimum: float, maximum: float,
                   excluded: int, tree: DeviceTree, geometry: Geometry,
                   counts: wp.array(dtype=wp.int32), statuses: wp.array(dtype=wp.int32), row: int):
            wp.static(ray_query)(row, origin, direction, minimum, maximum, excluded,
                                 tree, geometry, counts, statuses, counts, statuses)

    outputs = [("out_count", wp.array(dtype=wp.int32)), ("out_status", wp.array(dtype=wp.int32))]
    times, faces = "out_count", "out_status"
    if store_times:
        array = wp.array2d if mode == "all" else wp.array
        outputs = [("out_t", array(dtype=wp.float32)), ("out_face", array(dtype=wp.int32)), *outputs]
        times, faces = "out_t", "out_face"
    inputs = [("origins", wp.array(dtype=Vec)), ("directions", wp.array(dtype=Vec)),
              ("minimum", wp.array(dtype=wp.float32)), ("maximum", wp.array(dtype=wp.float32))]
    if exclusion:
        inputs.append(("excluded", wp.array(dtype=wp.int32)))
    excluded = "read_excluded(excluded, i)" if exclusion else "-1"
    body = [f"wp.static(ray_query)(i, read_origins(origins, i), read_directions(directions, i), read_minimum(minimum, i), read_maximum(maximum, i), {excluded}, "
            f"tree, geometry, {times}, {faces}, out_count, out_status)"]
    return bind_query(RayQuery, "ray_kernel", primitive, inputs, outputs, body,
                      {"ray_query": ray_query}, block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic, device=device, mode=mode, exclusion=exclusion,
                      native_providers=(ops, ray_box),
                      components=(("mode", mode), ("ray_box", ray_box.name),
                                  ("scheduling", "grouped" if group_leaves else "flat"),
                                  ("hit_evaluation", "stateful" if isinstance(ops, RayIteratorOps) else "single"),
                                  ("output", "times_and_faces" if store_times else "count_and_status")))
