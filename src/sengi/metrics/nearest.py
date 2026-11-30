"""Statically bound metric operations in a common float32 score domain."""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, runtime_checkable

import warp as wp

from sengi.warp.contracts import (
    DevicePrimitiveSpec, PrimitiveSpec, TraversalHints, WarpFunction, WarpType,
    resolve_capability, resolve_traversal_hints,
)
from sengi.warp.native import NativeHeaderProvider, NativeHeaders, package_headers

if TYPE_CHECKING:
    from sengi.bvh.device_tree import DeviceTree

QueryT = TypeVar("QueryT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
CandidateT = TypeVar("CandidateT")
PrimitiveIn = TypeVar("PrimitiveIn", contravariant=True)


@dataclass(frozen=True)
class NodeFilter(Generic[QueryT, DeviceDataT]):
    accepts: WarpFunction[[QueryT, "DeviceTree", DeviceDataT, int], bool]
    native: NativeHeaders | None = None


@dataclass(frozen=True)
class NodeRefinement(Generic[QueryT, DeviceDataT]):
    bound: WarpFunction[[QueryT, "DeviceTree", DeviceDataT, int], float]
    native: NativeHeaders | None = None


@dataclass(frozen=True)
class ItemCull(Generic[QueryT]):
    limit: WarpFunction[[QueryT, float], float]


@dataclass(frozen=True)
class Viewpoint(Generic[QueryT]):
    project: WarpFunction[[QueryT], wp.vec3]


@dataclass(frozen=True)
class PredicateContext(Generic[QueryT]):
    query_type: WarpType[QueryT]
    viewpoint: tuple[Viewpoint[QueryT]] | tuple[()] = ()


@dataclass(frozen=True)
class MetricOps(Generic[QueryT, DeviceDataT, ItemT, CandidateT, PointT]):
    """Both evaluate forms return a candidate and score without rescoring winners.

    Finite negative scores reject, nonfinite scores fail, and scores equal to
    the current limit remain eligible. Finalize receives only accepted candidates.
    """

    query_type: WarpType[QueryT]
    query_shape: tuple[int, ...]
    candidate_type: WarpType[CandidateT]
    valid: WarpFunction[[QueryT], bool]
    node_bound: WarpFunction[[QueryT, wp.vec3, wp.vec3], float]
    evaluate: WarpFunction[[QueryT, DeviceDataT, int, float], tuple[CandidateT, float]]
    evaluate_item: WarpFunction[[QueryT, ItemT, float], tuple[CandidateT, float]]
    finalize: WarpFunction[[QueryT, DeviceDataT, CandidateT], PointT]
    to_score: WarpFunction[[float], float]
    to_distance: WarpFunction[[float], float]
    traversal_hints: TraversalHints
    node_filters: tuple[NodeFilter[QueryT, DeviceDataT], ...] = ()
    node_refinements: tuple[NodeRefinement[QueryT, DeviceDataT], ...] = ()
    item_cull: tuple[ItemCull[QueryT]] | tuple[()] = ()
    viewpoint: tuple[Viewpoint[QueryT]] | tuple[()] = ()
    native: NativeHeaders | None = None


@runtime_checkable
class Metric(NativeHeaderProvider, Protocol[PrimitiveIn, QueryT, DeviceDataT, ItemT, CandidateT, PointT]):
    def bind(self, primitive: PrimitiveIn) -> MetricOps[QueryT, DeviceDataT, ItemT, CandidateT, PointT]: ...


@runtime_checkable
class Predicate(NativeHeaderProvider, Protocol[PrimitiveIn, QueryT, ItemT]):
    def bind(self, primitive: PrimitiveIn, context: PredicateContext[QueryT]) -> WarpFunction[[QueryT, ItemT], bool]: ...


@dataclass(frozen=True)
class EuclideanOps(Generic[DeviceDataT, ItemT, CandidateT, PointT]):
    """Primitive geometry and admissible box arithmetic for squared distance."""

    candidate_type: WarpType[CandidateT]
    node_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float]
    evaluate: WarpFunction[[PointT, DeviceDataT, int, float], tuple[CandidateT, float]]
    evaluate_item: WarpFunction[[PointT, ItemT, float], tuple[CandidateT, float]]
    finalize: WarpFunction[[PointT, DeviceDataT, CandidateT], PointT]
    item_cull: tuple[ItemCull[PointT]] | tuple[()] = ()
    native: NativeHeaders | None = None


@runtime_checkable
class EuclideanPrimitive(DevicePrimitiveSpec[DeviceDataT, ItemT, PointT],
                         Protocol[DeviceDataT, ItemT, CandidateT, PointT]):
    @property
    def euclidean(self) -> EuclideanOps[DeviceDataT, ItemT, CandidateT, PointT]: ...


class EuclideanPrimitiveSpec(PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT],
                             EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT],
                             Protocol[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]):
    """A host-packable primitive with Euclidean distance operations."""


_ANGULAR_HEADERS = package_headers("metrics", "angular.h")


@wp.func
def _identity_score(value: float):
    return value


@wp.func
def _euclidean_distance(score: float):
    return wp.sqrt(score)


@wp.func
def _square(distance: float):
    return distance * distance


@wp.func
def _finite(query: Any):
    return wp.isfinite(query)


@wp.func
def _unchanged_limit(query: Any, score: float):
    return score


@wp.func
def _euclidean_cull_limit(query: Any, score: float):
    return score * 1.000002 + 1.e-12 * wp.dot(query, query)


@lru_cache(maxsize=None)
def point_finalizer(Query, Geometry, Point):
    """Bind identity finalization for metrics that retain their reported point."""
    @wp.func
    def finalize(query: Query, geometry: Geometry, candidate: Point):
        return candidate
    return finalize


@lru_cache(maxsize=None)
def slot_evaluator(Query, Geometry, load, evaluate_item):
    """Bind slot evaluation through a primitive load and an item evaluator."""
    @wp.func
    def evaluate(query: Query, geometry: Geometry, slot: int, limit: float):
        return wp.static(evaluate_item)(query, wp.static(load)(geometry, slot), limit)
    return evaluate


@lru_cache(maxsize=None)
def projected_euclidean(space, Geometry, load, closest):
    """Adapt a point projection to the ordinary Euclidean score sequence."""
    Point = space.point_type

    @wp.func
    def evaluate_item(query: Point, item: Any, limit: float):
        point = wp.static(closest)(query, item)
        delta = query - point
        score = wp.dot(delta, delta)
        return point, wp.where(score < wp.inf, score, wp.nan)

    return EuclideanOps(Point, space.box_score, slot_evaluator(Point, Geometry, load, evaluate_item),
                        evaluate_item, point_finalizer(Point, Geometry, Point),
                        item_cull=(ItemCull(_euclidean_cull_limit),), native=space.native)


@dataclass(frozen=True)
class NearestCallbacks(Generic[ItemT, PointT]):
    """Item callbacks with finite nonnegative scores in public cap units."""

    evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]]
    lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float]
    native: NativeHeaders | None = None

    def __post_init__(self):
        if not isinstance(self.evaluate, wp.Function) or not isinstance(self.lower_bound, wp.Function):
            raise TypeError("evaluate and lower_bound must be decorated Warp functions")

    @lru_cache(maxsize=None)
    def bind(self, primitive: DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]):
        space = primitive.space
        Vec = space.point_type
        evaluate = self.evaluate

        @wp.func
        def evaluate_item(query: Vec, item: Any, limit: float):
            point, score = wp.static(evaluate)(query, item)
            return point, wp.where(wp.isfinite(score) and score >= 0.0, score, wp.nan)

        return MetricOps(Vec, space.point_shape, Vec, _finite, self.lower_bound,
                         slot_evaluator(Vec, primitive.data_type, primitive.load, evaluate_item),
                         evaluate_item, point_finalizer(Vec, primitive.data_type, Vec),
                         _identity_score, _identity_score,
                         traversal_hints=resolve_traversal_hints(primitive),
                         item_cull=(ItemCull(_unchanged_limit),),
                         native=self.native)


@dataclass(frozen=True)
class Euclidean:
    native: NativeHeaders | None = field(default=None, init=False)

    @lru_cache(maxsize=None)
    def bind(self, primitive: EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT]):
        ops = resolve_capability(primitive, EuclideanPrimitive, lambda provider: provider.euclidean,
                                 EuclideanOps)
        space = primitive.space
        return MetricOps(space.point_type, space.point_shape, ops.candidate_type, _finite,
                         ops.node_bound, ops.evaluate, ops.evaluate_item, ops.finalize,
                         _square, _euclidean_distance,
                         traversal_hints=resolve_traversal_hints(primitive), item_cull=ops.item_cull,
                         viewpoint=(Viewpoint(space.embed_point),), native=ops.native)


@wp.func_native("return bvh::angular_bound(origin, direction, lower, upper);")
def _angular_bound(origin: wp.vec3, direction: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> float: ...

@wp.func_native("return bvh::angular_segment(origin, direction, a, b);")
def _angular_segment(origin: wp.vec3, direction: wp.vec3, a: wp.vec3, b: wp.vec3) -> wp.vec4: ...

@dataclass(frozen=True)
class Angular:
    native: NativeHeaders | None = field(default=None, init=False)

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
        def evaluate_item(query: Query, item: Any, limit: float):
            a, b = wp.static(endpoints)(item)
            result = _angular_segment(viewpoint(query), direction(query),
                             wp.static(embed_point)(a), wp.static(embed_point)(b))
            return wp.static(project_point)(wp.vec3(result[0], result[1], result[2])), result[3]

        @wp.func
        def cull_limit(query: Query, score: float):
            return score + 4.e-7

        return MetricOps(Query, space.point_pair_shape, space.point_type, valid, bound,
                         slot_evaluator(Query, primitive.data_type, primitive.load, evaluate_item),
                         evaluate_item, point_finalizer(Query, primitive.data_type, space.point_type),
                         _identity_score, _identity_score,
                         traversal_hints=TraversalHints(), item_cull=(ItemCull(cull_limit),),
                         viewpoint=(Viewpoint(viewpoint),), native=_ANGULAR_HEADERS)


@dataclass(frozen=True)
class Silhouette:
    native: NativeHeaders | None = field(default=None, init=False)

    def bind(self, primitive, context):
        normal_sides = getattr(primitive, "normal_sides", None)
        if normal_sides is None or not context.viewpoint:
            raise TypeError("Silhouette requires adjacent normals and a metric viewpoint")
        Query, viewpoint = context.query_type, context.viewpoint[0].project

        @wp.func
        def accepts(query: Query, item: Any):
            anchor, n0, n1 = wp.static(normal_sides)(item)
            view = wp.static(viewpoint)(query)-anchor
            a, b = wp.dot(view, n0), wp.dot(view, n1)
            return (a <= 0.0 and b >= 0.0) or (a >= 0.0 and b <= 0.0)

        return accepts
