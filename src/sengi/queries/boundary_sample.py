"""Boundary sampling with static measure and region policies."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Generic, TypeVar

import jax.numpy as jnp
import warp as wp

from sengi.geometry.point_operations import POINT_OPERATIONS_HEADERS
from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.boundary.sampling import MEASURE, SamplingMeta
from sengi.bvh.device_tree import DeviceTree
from sengi.bvh.traversal.abi import TRAVERSAL_ABI
from sengi.bvh.traversal.weighted import make_weighted_descent
from sengi.queries.nearest import prepare_nearest
from sengi.warp.contracts import make_struct, resolve_capability, validate_warp_callbacks
from sengi.warp.launch import ArrayQuery, bind_query, cache_query
from sengi.util.headers import NativeHeaders, merge_native_headers, resolve_native_headers

H = TypeVar("H")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
P = TypeVar("P")
Q = TypeVar("Q")


@dataclass(frozen=True)
class RegionOps(Generic[Q, P]):
    """overlaps is conservative; contains tests the sampled point itself."""
    query_type: Any
    query_shape: tuple
    valid: Any
    overlaps: Any
    contains: Any
    native: NativeHeaders | None = None


@lru_cache(maxsize=None)
def _ball_region(primitive, arithmetic):
    space = primitive.space
    Vec, box_score = space.point_type, space.conservative_box_score

    @wp.func
    def valid(query: Vec, radius: float):
        return wp.isfinite(query) and not (radius != radius) and radius >= 0.0

    @wp.func_native("return bvh::Fp32::mul(radius, radius);")
    def score_cap(radius: float) -> float: ...

    @wp.func_native(f"return bvh::rounded_squared_distance<{arithmetic.native_type}>(query, point);")
    def point_score(query: Vec, point: Vec) -> float: ...

    @wp.func
    def overlaps(query: Vec, radius: float, lower: wp.vec3, upper: wp.vec3):
        # The directed box score is admissible for the sample's rounded
        # point score in either policy. A closed cap keeps equality.
        return wp.static(box_score)(query, lower, upper) <= score_cap(radius)

    @wp.func
    def contains(query: Vec, radius: float, point: Vec):
        return point_score(query, point) <= score_cap(radius)

    return RegionOps(Vec, space.point_shape, valid, overlaps, contains,
                     merge_native_headers(resolve_native_headers(space), POINT_OPERATIONS_HEADERS))


@dataclass(frozen=True)
class BoundarySampleQuery(ArrayQuery, Generic[H, D, ItemT, P, Q]):
    region: object

    def __call__(self, metadata, queries, radii, randoms, *, order=None):
        tree, geometry = metadata.data
        queries, caps, shape = prepare_nearest(self.region, queries, radii)
        randoms = jnp.asarray(randoms, jnp.float32)
        if randoms.shape[-1:] != (3,):
            raise ValueError("randoms must have trailing shape (3,)")
        randoms = jnp.broadcast_to(randoms, shape+(3,)).reshape(-1, 3)
        return self.launch(tree, geometry, shape, queries, caps, randoms, order=order,
                           metadata=(metadata,))


def bind(spec, measure=None, region=None, *, arithmetic: Arithmetic = FP32, block_dim=256):
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    measure = resolve_capability(primitive, MEASURE, measure, arithmetic=arithmetic)
    region = _ball_region(primitive, arithmetic) if region is None else region
    return _make_boundary_sample(primitive, arithmetic, measure, region, block_dim)


@cache_query
def _make_boundary_sample(primitive, arithmetic, measure, region, block_dim):
    if not 1 <= block_dim <= 1024:
        raise ValueError("invalid block dimension")
    validate_warp_callbacks(measure.sample, region.valid, region.overlaps, region.contains)
    Vec, Query, Geometry = primitive.space.point_type, region.query_type, primitive.data_type

    Context = make_struct("BoundarySampleContext", {"query": Query, "radius": wp.float32})

    @wp.func
    def node_overlaps(context: Context, lower: wp.vec3, upper: wp.vec3):
        return wp.static(region.overlaps)(context.query, context.radius, lower, upper)

    # The query binder already collects the region's native headers.
    descent = make_weighted_descent(Context, node_overlaps)

    @wp.func
    def sample(query: Query, radius: float, randoms: wp.vec3, tree: DeviceTree,
               geometry: Geometry, meta: SamplingMeta):
        point, normal, density, index, status = Vec(0.0), Vec(0.0), float(0.0), int(-1), int(0)
        if (not wp.static(region.valid)(query, radius) or not wp.isfinite(randoms)
                or wp.min(randoms) < 0.0 or wp.max(randoms) >= 1.0):
            return point, normal, density, index, -1
        begin, end, u, probability = wp.static(descent.device)(
            tree, Context(query, radius), meta.node_weight, randoms[0])
        total, selected = float(0.0), int(-1)
        for slot in range(begin, end):
            item = wp.static(primitive.load)(geometry, slot)
            lower, upper = wp.static(primitive.bounds_of_item)(item)
            if meta.primitive_weight[slot] > 0.0 and wp.static(region.overlaps)(query, radius, lower, upper):
                total += meta.primitive_weight[slot]
                selected = slot
        if total <= 0.0:
            return point, normal, density, index, status
        threshold, accumulated = u*total, float(0.0)
        for slot in range(begin, end):
            item = wp.static(primitive.load)(geometry, slot)
            lower, upper = wp.static(primitive.bounds_of_item)(item)
            if meta.primitive_weight[slot] > 0.0 and wp.static(region.overlaps)(query, radius, lower, upper):
                accumulated += meta.primitive_weight[slot]
                if threshold < accumulated:
                    selected = slot
                    break
        candidate, candidate_normal, local_pdf = wp.static(measure.sample)(
            wp.static(primitive.load)(geometry, selected), wp.vec2(randoms[1], randoms[2]))
        if not wp.isfinite(candidate) or not wp.isfinite(candidate_normal) or not wp.isfinite(local_pdf) or local_pdf < 0.0:
            return point, normal, density, index, -1
        if local_pdf == 0.0:
            return point, normal, density, index, status
        if not wp.static(region.contains)(query, radius, candidate):
            return point, normal, density, index, status
        density = probability*(meta.primitive_weight[selected]/total)*local_pdf
        if density <= 0.0:
            return point, normal, float(0.0), index, -1
        return candidate, candidate_normal, density, tree.prim_ids[selected], 1

    inputs = [("points", wp.array(dtype=Query)), ("radii", wp.array(dtype=wp.float32)),
              ("randoms", wp.array(dtype=wp.vec3))]
    outputs = [("out_point", wp.array(dtype=Vec)), ("out_normal", wp.array(dtype=Vec)),
               ("out_pdf", wp.array(dtype=wp.float32)), ("out_id", wp.array(dtype=wp.int32)),
               ("out_status", wp.array(dtype=wp.int32))]
    body = ["p, n, pdf, index, status = wp.static(sample)(read_points(points, i), read_radii(radii, i), read_randoms(randoms, i), tree, geometry, meta)",
            "store_array(out_point, i, p)", "store_array(out_normal, i, n)", "store_array(out_pdf, i, pdf)", "store_array(out_id, i, index)", "store_array(out_status, i, status)"]
    return bind_query(BoundarySampleQuery, "boundary_sample_kernel", primitive, inputs, outputs, body,
        {"sample": sample}, block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic,
        device=sample, groups=(("meta", SamplingMeta),), region=region, native_providers=(measure, region),
        native_requirements=(descent.build_options,),
        components=(("selection", "packed_weighted_descent"), ("region", type(region).__name__),
                    ("measure", type(measure).__name__)))
