"""Statically bound metric operations in a common float32 score domain."""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, runtime_checkable

import warp as wp

from sengi.util.precision import Arithmetic, FP32
from sengi.geometry.point_operations import POINT_OPERATIONS_HEADERS, SEGMENT_DISTANCE_HEADERS
from sengi.geometry.scalars import NAN_HEADERS, quiet_nan
from sengi.metrics.robin import ROBIN_GEOMETRY, RobinGeometryDevicePrimitive, RobinGeometryOps, bind_euclidean_robin
from sengi.warp.contracts import (
    CapabilityFamily,
    Capability, DevicePrimitiveSpec, PrimitiveSpec, TraversalHints, WarpFunction, WarpType,
    as_warp_function, resolve_capability, resolve_traversal_hints,
)
from sengi.util.headers import (
    NativeHeaderProvider, NativeHeaders, merge_native_headers, package_headers, resolve_native_headers,
)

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
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)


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
    def bind(self, primitive: PrimitiveIn, arithmetic: Arithmetic) -> MetricOps[QueryT, DeviceDataT, ItemT, CandidateT, PointT]: ...


@runtime_checkable
class Predicate(NativeHeaderProvider, Protocol[PrimitiveIn, QueryT, ItemT]):
    def bind(self, primitive: PrimitiveIn, context: PredicateContext[QueryT], arithmetic: Arithmetic) -> WarpFunction[[QueryT, ItemT], bool]: ...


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


    def __post_init__(self):
        resolve_native_headers(self)
        for callback in (self.node_bound, self.evaluate, self.evaluate_item, self.finalize,
                         *(cull.limit for cull in self.item_cull)):
            as_warp_function(callback)


@runtime_checkable
class EuclideanPrimitive(DevicePrimitiveSpec[DeviceDataT, ItemT, PointT],
                         Protocol[DeviceDataT, ItemT, CandidateT, PointT]):
    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[DeviceDataT, ItemT, CandidateT, PointT]]: ...


class EuclideanPrimitiveSpec(PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT],
                             EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT],
                             Protocol[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]):
    """A host-packable primitive with Euclidean distance operations."""


CD = TypeVar("CD")
FD = TypeVar("FD")


class EuclideanRobinPrimitive(EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT],
                              RobinGeometryDevicePrimitive[DeviceDataT, ItemT, PointT, CD, FD],
                              Protocol[DeviceDataT, ItemT, CandidateT, PointT, CD, FD]):
    """Device primitive with Euclidean projection and Robin geometry."""


class EuclideanRobinPrimitiveSpec(
    PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT],
    EuclideanRobinPrimitive[DeviceDataT, ItemT, CandidateT, PointT, CD, FD],
    Protocol[HostDataT, DeviceDataT, ItemT, CandidateT, PointT, CD, FD],
):
    """Host-packable provider of Euclidean and Robin geometry."""


@runtime_checkable
class _HasEuclidean(Protocol):
    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[Any, Any, Any, Any]]: ...


EUCLIDEAN = Capability(_HasEuclidean, lambda provider: provider.euclidean, EuclideanOps, specialized=True)

H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")


@dataclass(frozen=True)
class EndpointOps(Generic[I, P]):
    endpoints: WarpFunction[[I], tuple[P, P]]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.endpoints)


@dataclass(frozen=True)
class AdjacentNormalOps(Generic[I]):
    sides: WarpFunction[[I], tuple[wp.vec3, wp.vec3, wp.vec3]]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.sides)


@runtime_checkable
class _HasEndpoint(Protocol):
    @property
    def endpoints(self) -> EndpointOps[Any, Any]: ...


ENDPOINTS = Capability(_HasEndpoint, lambda provider: provider.endpoints, EndpointOps)


@runtime_checkable
class EndpointDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P]):
    @property
    def endpoints(self) -> EndpointOps[I, P]: ...


class EndpointPrimitive(PrimitiveSpec[H, D, I, P], EndpointDevicePrimitive[D, I, P],
                       Protocol[H, D, I, P]):
    """Host-packable provider of endpoints operations."""

@runtime_checkable
class _HasAdjacentNormal(Protocol):
    @property
    def adjacent_normals(self) -> AdjacentNormalOps[Any]: ...


ADJACENT_NORMALS = Capability(_HasAdjacentNormal, lambda provider: provider.adjacent_normals, AdjacentNormalOps)


@runtime_checkable
class AdjacentNormalDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P]):
    @property
    def adjacent_normals(self) -> AdjacentNormalOps[I]: ...


class AdjacentNormalPrimitive(PrimitiveSpec[H, D, I, P], AdjacentNormalDevicePrimitive[D, I, P],
                       Protocol[H, D, I, P]):
    """Host-packable provider of adjacent normals operations."""


class EndpointNormalPrimitive(
    EndpointPrimitive[H, D, I, P], AdjacentNormalPrimitive[H, D, I, P],
    Protocol[H, D, I, P],
):
    """Host-packable endpoints and adjacent normals for Angular and Silhouette."""


class EuclideanNormalDevicePrimitive(
    EuclideanPrimitive[D, I, CandidateT, P], AdjacentNormalDevicePrimitive[D, I, P],
    Protocol[D, I, CandidateT, P],
):
    """Euclidean geometry with adjacent normals for silhouette predicates."""


class EuclideanNormalPrimitive(
    PrimitiveSpec[H, D, I, P], EuclideanNormalDevicePrimitive[D, I, CandidateT, P],
    Protocol[H, D, I, CandidateT, P],
):
    """Host-packable Euclidean geometry with adjacent normals."""


_ANGULAR_HEADERS = package_headers("metrics", "angular.h").merged(FP32.native)
_FEATURE_HEADERS = package_headers("metrics", "feature.h").merged(SEGMENT_DISTANCE_HEADERS)


@wp.func
def _identity_score(value: float):
    return value


@lru_cache(maxsize=None)
def _euclidean_distance(arithmetic):
    @wp.func_native(f"return bvh::rounded_sqrt({arithmetic.native_type}{{}}, score);")
    def distance(score: float) -> float: ...

    return distance


@wp.func_native("return bvh::Fp32::mul(distance, distance);")
def _square(distance: float) -> float: ...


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


def projected_euclidean(space, Geometry, load, closest, *, arithmetic: Arithmetic = FP32, native=None):
    """Adapt a point projection to the ordinary Euclidean score sequence."""
    headers = merge_native_headers(resolve_native_headers(space), native, NAN_HEADERS, POINT_OPERATIONS_HEADERS)
    return _projected_euclidean(space, Geometry, load, closest, headers, arithmetic, None)


def point_euclidean(space, Geometry, load, closest, bounds, *, arithmetic: Arithmetic = FP32):
    """Score singleton items directly, using their bounds only on score overflow."""
    headers = merge_native_headers(resolve_native_headers(space), NAN_HEADERS, POINT_OPERATIONS_HEADERS)
    return _projected_euclidean(space, Geometry, load, closest, headers, arithmetic, bounds)


@lru_cache(maxsize=None)
def _projected_euclidean(space, Geometry, load, closest, headers, arithmetic, point_bounds):
    Point = space.point_type
    node_bound = space.conservative_box_score

    @wp.func_native(f"return bvh::rounded_squared_distance<{arithmetic.native_type}>(query, point);")
    def squared_distance(query: Point, point: Point) -> float: ...

    @wp.func
    def evaluate_item(query: Point, item: Any, limit: float):
        point = wp.static(closest)(query, item)
        # The projection is inside the primitive bounds. The score's
        # operations preserve the directed box lower bound in both modes.
        score = squared_distance(query, point)
        if score < wp.inf:
            return point, score
        if wp.static(point_bounds is not None):
            # A point score already did all of the work of the singleton
            # box test. Use the bound on overflow to preserve rejection
            # of an out-of-range item before signaling score failure.
            lo, hi = wp.static(point_bounds)(item)
            if wp.static(node_bound)(query, lo, hi) > _euclidean_cull_limit(query, limit):
                return point, -1.0
        return point, quiet_nan()

    return EuclideanOps(Point, node_bound, slot_evaluator(Point, Geometry, load, evaluate_item),
                        evaluate_item, point_finalizer(Point, Geometry, Point),
                        item_cull=() if point_bounds is not None else (ItemCull(_euclidean_cull_limit),),
                        native=headers)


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
    def bind(self, primitive: DevicePrimitiveSpec[DeviceDataT, ItemT, PointT], arithmetic: Arithmetic):
        space = primitive.space
        Vec = space.point_type
        evaluate = self.evaluate

        @wp.func
        def evaluate_item(query: Vec, item: Any, limit: float):
            point, score = wp.static(evaluate)(query, item)
            return point, wp.where(wp.isfinite(score) and score >= 0.0, score, quiet_nan())

        return MetricOps(Vec, space.point_shape, Vec, _finite, self.lower_bound,
                         slot_evaluator(Vec, primitive.data_type, primitive.load, evaluate_item),
                         evaluate_item, point_finalizer(Vec, primitive.data_type, Vec),
                         _identity_score, _identity_score,
                         traversal_hints=resolve_traversal_hints(primitive),
                         item_cull=(ItemCull(_unchanged_limit),),
                         native=merge_native_headers(resolve_native_headers(self), resolve_native_headers(primitive),
                                                     NAN_HEADERS))


@dataclass(frozen=True)
class Euclidean:
    native: NativeHeaders | None = field(default=None, init=False)

    @lru_cache(maxsize=None)
    def bind(self, primitive: EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT], arithmetic: Arithmetic):
        return _bind_euclidean(primitive, resolve_capability(primitive, EUCLIDEAN, arithmetic=arithmetic), arithmetic)

    def bind_robin(self, primitive: EuclideanRobinPrimitive[DeviceDataT, ItemT, CandidateT, PointT, CD, FD], arithmetic: Arithmetic):
        geometry = resolve_capability(primitive, ROBIN_GEOMETRY, arithmetic=arithmetic)
        return bind_euclidean_robin(primitive, self.bind(primitive, arithmetic), geometry, arithmetic)

    @staticmethod
    def with_robin_geometry(geometry: RobinGeometryOps[D, I, P, CD, FD]):
        return _ExplicitRobinGeometry(geometry)

    @staticmethod
    def with_ops(ops):
        return _ExplicitEuclidean(ops)


@dataclass(frozen=True)
class _ExplicitRobinGeometry(Generic[D, I, P, CD, FD]):
    geometry: RobinGeometryOps[D, I, P, CD, FD]
    native = None

    def __post_init__(self):
        if not isinstance(self.geometry, RobinGeometryOps):
            raise TypeError("expected a RobinGeometryOps capability record")

    def bind_robin(self, primitive: EuclideanPrimitive[D, I, CandidateT, P], arithmetic: Arithmetic):
        geometry = resolve_capability(primitive, ROBIN_GEOMETRY, self.geometry, arithmetic=arithmetic)
        return bind_euclidean_robin(primitive, Euclidean().bind(primitive, arithmetic), geometry, arithmetic)


@dataclass(frozen=True)
class _ExplicitEuclidean:
    ops: EuclideanOps
    native: NativeHeaders | None = field(default=None, init=False)

    def __post_init__(self):
        if not isinstance(self.ops, EuclideanOps):
            raise TypeError("expected a EuclideanOps capability record")

    def bind(self, primitive, arithmetic: Arithmetic):
        return _bind_euclidean(primitive, resolve_capability(primitive, EUCLIDEAN, self.ops, arithmetic=arithmetic), arithmetic)


@lru_cache(maxsize=None)
def _bind_euclidean(primitive, ops, arithmetic):
    space = primitive.space
    space_native = resolve_native_headers(space)
    return MetricOps(space.point_type, space.point_shape, ops.candidate_type, _finite,
                     ops.node_bound, ops.evaluate, ops.evaluate_item, ops.finalize,
                     _square, _euclidean_distance(arithmetic),
                     traversal_hints=resolve_traversal_hints(primitive), item_cull=ops.item_cull,
                     viewpoint=(Viewpoint(space.embed_point, space_native),),
                     native=merge_native_headers(resolve_native_headers(ops), space_native, arithmetic.native))


@dataclass(frozen=True)
class Angular:
    native: NativeHeaders | None = field(default=_ANGULAR_HEADERS, init=False)

    def bind(self, primitive: EndpointDevicePrimitive[D, I, P], arithmetic: Arithmetic):
        return _bind_angular(primitive, resolve_capability(primitive, ENDPOINTS, arithmetic=arithmetic), arithmetic)

    @staticmethod
    def with_endpoints(ops):
        return _ExplicitAngular(ops)


@dataclass(frozen=True)
class _ExplicitAngular:
    ops: EndpointOps
    native: NativeHeaders | None = field(default=_ANGULAR_HEADERS, init=False)

    def __post_init__(self):
        if not isinstance(self.ops, EndpointOps):
            raise TypeError("expected an EndpointOps capability record")

    def bind(self, primitive, arithmetic: Arithmetic):
        return _bind_angular(primitive, resolve_capability(primitive, ENDPOINTS, self.ops, arithmetic=arithmetic), arithmetic)


@lru_cache(maxsize=None)
def _bind_angular(primitive, ops, arithmetic):
    @wp.func_native(f"return bvh::angular_bound<{arithmetic.native_type}>(origin, direction, lower, upper);")
    def angular_bound(origin: wp.vec3, direction: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> float: ...

    @wp.func_native(f"return bvh::angular_segment<{arithmetic.native_type}>(origin, direction, a, b);")
    def angular_segment(origin: wp.vec3, direction: wp.vec3, a: wp.vec3, b: wp.vec3) -> wp.vec4: ...


    endpoints = ops.endpoints
    space = primitive.space
    space_native = resolve_native_headers(space)
    Query = space.point_pair_type
    embed_point, embed_direction, project_point = space.embed_point, space.embed_direction, space.project_point
    point_pair_row = space.point_pair_row

    @wp.func
    def valid(query: Query):
        return wp.isfinite(query) and wp.max(wp.abs(query[1])) > 0.0

    @wp.func
    def viewpoint(query: Query):
        return wp.static(embed_point)(wp.static(point_pair_row)(query, 0))

    @wp.func
    def direction(query: Query):
        return wp.static(embed_direction)(wp.static(point_pair_row)(query, 1))

    @wp.func
    def bound(query: Query, lower: wp.vec3, upper: wp.vec3):
        return angular_bound(viewpoint(query), direction(query), lower, upper)

    @wp.func
    def evaluate_item(query: Query, item: Any, limit: float):
        a, b = wp.static(endpoints)(item)
        result = angular_segment(viewpoint(query), direction(query),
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
                     viewpoint=(Viewpoint(viewpoint, space_native),),
                     native=merge_native_headers(_ANGULAR_HEADERS, resolve_native_headers(ops), space_native,
                                                 resolve_native_headers(primitive)))


@dataclass(frozen=True)
class Silhouette:
    native: NativeHeaders | None = field(default=None, init=False)

    def bind(self, primitive: AdjacentNormalDevicePrimitive[D, I, P], context, arithmetic: Arithmetic):
        return _bind_silhouette(resolve_capability(primitive, ADJACENT_NORMALS, arithmetic=arithmetic), context, arithmetic)

    @staticmethod
    def with_adjacent_normals(ops):
        return _ExplicitSilhouette(ops)


@dataclass(frozen=True)
class _ExplicitSilhouette:
    ops: AdjacentNormalOps

    def __post_init__(self):
        if not isinstance(self.ops, AdjacentNormalOps):
            raise TypeError("expected an AdjacentNormalOps capability record")

    @property
    def native(self):
        return self.ops.native

    def bind(self, primitive, context, arithmetic: Arithmetic):
        return _bind_silhouette(resolve_capability(primitive, ADJACENT_NORMALS, self.ops, arithmetic=arithmetic), context, arithmetic)


@lru_cache(maxsize=None)
def _bind_silhouette(ops, context, arithmetic):
    normal_sides = ops.sides
    if not context.viewpoint:
        raise TypeError("Silhouette requires a metric viewpoint")
    Query, viewpoint = context.query_type, context.viewpoint[0].project

    @wp.func_native(f"return bvh::feature_visible<{arithmetic.native_type}>(point, anchor, n0, n1);")
    def visible(point: wp.vec3, anchor: wp.vec3, n0: wp.vec3, n1: wp.vec3) -> bool: ...

    @wp.func
    def accepts(query: Query, item: Any):
        anchor, n0, n1 = wp.static(normal_sides)(item)
        return visible(wp.static(viewpoint)(query), anchor, n0, n1)

    accepts.native = merge_native_headers(resolve_native_headers(ops), _FEATURE_HEADERS,
                                          resolve_native_headers(context.viewpoint[0]))
    return accepts
