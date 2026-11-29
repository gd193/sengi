"""Static nearest-query policies; bounds and minimizers share score units."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Generic, Protocol, TypeVar

from sengi.warp.native import NativeHeaders, package_headers
from sengi.warp.contracts import FusedNearestOps, PrimitiveSpec, WarpFunction, WarpType

import warp as wp


QueryT = TypeVar("QueryT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
DeviceDataT = TypeVar("DeviceDataT")
HostDataT = TypeVar("HostDataT")


@dataclass(frozen=True)
class NearestOps(Generic[QueryT, ItemT, PointT]):
    query_type: WarpType[QueryT]
    query_shape: tuple[int, ...]
    valid: WarpFunction[[QueryT], bool]
    node_bound: WarpFunction[[QueryT, wp.vec3, wp.vec3], float]
    closest: WarpFunction[[QueryT, ItemT], tuple[PointT, float]]
    to_score: WarpFunction[[float], float]
    to_distance: WarpFunction[[float], float]
    cull_limit: WarpFunction[[QueryT, float], float]
    node_bound_with_data: WarpFunction[..., float] | None = None
    viewpoint: WarpFunction[[QueryT], wp.vec3] | None = None
    cull_items: bool = True
    node_filter: WarpFunction[..., bool] | None = None
    group_leaves: bool = False
    cache_nearest_bounds: bool = True
    # Slot-based evaluation keeps coordinate reconstruction out of selection.
    score_at: WarpFunction[[QueryT, Any, int], float] | None = None
    point_at: WarpFunction[[QueryT, Any, int], PointT] | None = None
    # Single-nearest resolves this optional capability before generating its walker.
    bind_fused: Callable[
        ["NearestOps[QueryT, ItemT, PointT]"], FusedNearestOps[QueryT, Any, ItemT, PointT] | None,
    ] | None = None

    native: NativeHeaders | None = None


class NearestPolicy(Protocol[DeviceDataT, ItemT, PointT, QueryT]):
    def bind(self, primitive: PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]) -> NearestOps[QueryT, ItemT, PointT]: ...


class NearestPredicate(Protocol[DeviceDataT, ItemT, PointT, QueryT]):
    def bind(self, primitive: PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT],
             ops: NearestOps[QueryT, ItemT, PointT]) -> WarpFunction[[QueryT, ItemT], bool]: ...


_ANGULAR_HEADERS = package_headers("metrics", "angular.h")


@wp.func
def _identity_score(value: float):
    return value


@wp.func
def _euclidean_distance(score: float):
    return wp.sqrt(score)


@dataclass(frozen=True)
class NearestCallbacks(Generic[ItemT, PointT]):
    """Immutable nearest policy; scores and distance caps use callback units."""
    evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]]
    lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float]
    native: NativeHeaders | None = None

    @lru_cache(maxsize=None)
    def bind(self, primitive: PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]) -> NearestOps[PointT, ItemT, PointT]:
        space = primitive.space
        Vec = space.point_type
        evaluate = self.evaluate

        @wp.func
        def valid(query: Vec):
            return wp.isfinite(query)

        @wp.func
        def closest(query: Vec, item: Any):
            point, score = wp.static(evaluate)(query, item)
            return point, wp.where(wp.isfinite(score) and score >= 0.0, score, wp.nan)

        @wp.func
        def cull_limit(query: Vec, score: float):
            return score

        return NearestOps(Vec, space.point_shape, valid, self.lower_bound, closest,
                          _identity_score, _identity_score, cull_limit,
                          group_leaves=getattr(primitive, "point_bounds", False), native=self.native)


@dataclass(frozen=True)
class Euclidean:
    @lru_cache(maxsize=None)
    def bind(self, primitive: PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]) -> NearestOps[PointT, ItemT, PointT]:
        closest_primitive = getattr(primitive, "closest_euclidean", None)
        if closest_primitive is None:
            raise TypeError("primitive has no Euclidean minimizer")
        space = primitive.space
        Vec = space.point_type
        score_primitive = getattr(primitive, "score_euclidean_at", None)
        point_primitive = getattr(primitive, "closest_euclidean_at", None)

        @wp.func
        def valid(query: Vec):
            return wp.isfinite(query)

        @wp.func
        def closest(query: Vec, item: Any):
            point = wp.static(closest_primitive)(query, item)
            delta = query-point
            score = wp.dot(delta, delta)
            return point, wp.where(score < wp.inf, score, wp.nan)

        @wp.func
        def to_score(distance: float):
            return distance*distance

        @wp.func
        def cull_limit(query: Vec, score: float):
            return score*1.000002 + 1.e-12*wp.dot(query, query)

        group_leaves = getattr(primitive, "point_bounds", False) or getattr(primitive, "group_leaves", False)
        score_at = point_at = None
        if score_primitive is not None and point_primitive is not None:
            Geometry = primitive.data_type
            point_at = point_primitive

            @wp.func
            def score_at(query: Vec, geometry: Geometry, slot: int):
                score = wp.float32(wp.static(score_primitive)(query, geometry, slot))
                return wp.where(score < wp.inf, score, wp.nan)

        node_bound = space.conservative_box_score if score_at is not None else space.box_score
        bind_primitive_fused = getattr(primitive, "bind_fused_euclidean", None)

        def bind_fused(ops):
            # Custom metrics may derive their operations from Euclidean.
            # The primitive's fast path requires the original score policy.
            return bind_primitive_fused(primitive) if ops == bound else None

        bound = NearestOps(Vec, space.point_shape, valid, node_bound, closest, to_score, _euclidean_distance,
                           cull_limit, viewpoint=space.embed_point, group_leaves=group_leaves,
                           cache_nearest_bounds=getattr(primitive, "cache_nearest_bounds", True),
                           score_at=score_at, point_at=point_at,
                           bind_fused=bind_fused if bind_primitive_fused is not None else None,
                           native=space.native)
        return bound


@wp.func_native("return bvh::angular_bound(origin, direction, lower, upper);")
def _angular_bound(origin: wp.vec3, direction: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> float: ...

@wp.func_native("return bvh::angular_segment(origin, direction, a, b);")
def _angular_segment(origin: wp.vec3, direction: wp.vec3, a: wp.vec3, b: wp.vec3) -> wp.vec4: ...

@dataclass(frozen=True)
class Angular:
    @lru_cache(maxsize=None)
    def bind(self, primitive):
        endpoints = getattr(primitive, "segment_endpoints", None)
        if endpoints is None:
            raise TypeError("Angular requires a point or segment endpoint operation")
        space = primitive.space
        Query = space.point_pair_type
        embed_point, project_point = space.embed_point, space.project_point
        point_pair_row = space.point_pair_row

        @wp.func
        def valid(query: Query):
            return wp.isfinite(query) and wp.max(wp.abs(query[1])) > 0.0

        @wp.func
        def viewpoint(query: Query):
            return wp.static(embed_point)(wp.static(point_pair_row)(query, 0))

        @wp.func
        def direction(query: Query):
            return wp.static(embed_point)(wp.static(point_pair_row)(query, 1))

        @wp.func
        def bound(query: Query, lower: wp.vec3, upper: wp.vec3):
            return _angular_bound(viewpoint(query), direction(query), lower, upper)

        @wp.func
        def closest(query: Query, item: Any):
            a, b = wp.static(endpoints)(item)
            result = _angular_segment(viewpoint(query), direction(query),
                             wp.static(embed_point)(a), wp.static(embed_point)(b))
            return wp.static(project_point)(wp.vec3(result[0], result[1], result[2])), result[3]

        @wp.func
        def cull_limit(query: Query, score: float):
            return score + 4.e-7

        return NearestOps(Query, space.point_pair_shape, valid, bound, closest,
                          _identity_score, _identity_score, cull_limit, viewpoint=viewpoint, native=_ANGULAR_HEADERS)


@dataclass(frozen=True)
class Silhouette:
    def bind(self, primitive, ops):
        normal_sides = getattr(primitive, "normal_sides", None)
        if normal_sides is None or ops.viewpoint is None:
            raise TypeError("Silhouette requires adjacent normals and a metric viewpoint")
        Query, viewpoint = ops.query_type, ops.viewpoint

        @wp.func
        def accepts(query: Query, item: Any):
            anchor, n0, n1 = wp.static(normal_sides)(item)
            view = wp.static(viewpoint)(query)-anchor
            a, b = wp.dot(view, n0), wp.dot(view, n1)
            return (a <= 0.0 and b >= 0.0) or (a >= 0.0 and b <= 0.0)

        return accepts
