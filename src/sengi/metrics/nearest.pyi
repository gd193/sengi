"""Statically bound metric operations in a common float32 score domain."""
from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

import warp as wp

from sengi.util.precision import Arithmetic, FP32
from sengi.warp.contracts import (
    CapabilityFamily,
    Capability, DevicePrimitiveSpec, PrimitiveSpec, TraversalHints, WarpFunction, WarpType, PointPair, SpaceSpec,
)
from sengi.metrics.robin import RobinGeometryDevicePrimitive, RobinGeometryOps, RobinOps
from sengi.util.headers import NativeHeaderProvider, NativeHeaders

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


@runtime_checkable
class _HasEuclidean(Protocol):
    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[Any, Any, Any, Any]]: ...


EUCLIDEAN = Capability(_HasEuclidean, lambda provider: provider.euclidean, EuclideanOps)

H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")


@dataclass(frozen=True)
class EndpointOps(Generic[I, P]):
    endpoints: WarpFunction[[I], tuple[P, P]]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class AdjacentNormalOps(Generic[I]):
    sides: WarpFunction[[I], tuple[wp.vec3, wp.vec3, wp.vec3]]
    native: NativeHeaders | None = None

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


class EuclideanRobinPrimitiveSpec(
    PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT],
    EuclideanRobinPrimitive[DeviceDataT, ItemT, CandidateT, PointT, CD, FD],
    Protocol[HostDataT, DeviceDataT, ItemT, CandidateT, PointT, CD, FD],
):
    """Host-packable provider of Euclidean and Robin geometry."""


@dataclass(frozen=True)
class NearestCallbacks(Generic[ItemT, PointT]):
    evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]]
    lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float]
    native: NativeHeaders | None = None

    def bind(self, primitive: DevicePrimitiveSpec[DeviceDataT, ItemT, PointT], arithmetic: Arithmetic) -> MetricOps[PointT, DeviceDataT, ItemT, PointT, PointT]: ...

@dataclass(frozen=True)
class Euclidean:
    native: NativeHeaders | None = field(default=None, init=False)
    def bind(self, primitive: EuclideanPrimitive[D, I, CandidateT, P], arithmetic: Arithmetic) -> MetricOps[P, D, I, CandidateT, P]: ...
    def bind_robin(self, primitive: EuclideanRobinPrimitive[D, I, CandidateT, P, CD, FD], arithmetic: Arithmetic) -> RobinOps[P, D, I, CD, FD]: ...
    @staticmethod
    def with_ops(ops: EuclideanOps[D, I, CandidateT, P]) -> Metric[DevicePrimitiveSpec[D, I, P], P, D, I, CandidateT, P]: ...
    @staticmethod
    def with_robin_geometry(geometry: RobinGeometryOps[D, I, P, CD, FD]
                            ) -> _ExplicitRobinGeometry[D, I, P, CD, FD]: ...


class _ExplicitRobinGeometry(Generic[D, I, P, CD, FD]):
    native: NativeHeaders | None
    def bind_robin(self, primitive: EuclideanPrimitive[D, I, CandidateT, P], arithmetic: Arithmetic) -> RobinOps[P, D, I, CD, FD]: ...


@dataclass(frozen=True)
class Angular:
    native: NativeHeaders | None = field(default=None, init=False)
    def bind(self, primitive: EndpointDevicePrimitive[D, I, P], arithmetic: Arithmetic) -> MetricOps[PointPair, D, I, P, P]: ...
    @staticmethod
    def with_endpoints(ops: EndpointOps[I, P]) -> _ExplicitAngular[I, P]: ...


class _ExplicitAngular(Generic[I, P]):
    native: NativeHeaders | None
    def bind(self, primitive: DevicePrimitiveSpec[D, I, P], arithmetic: Arithmetic) -> MetricOps[PointPair, D, I, P, P]: ...


@dataclass(frozen=True)
class Silhouette:
    native: NativeHeaders | None = field(default=None, init=False)
    def bind(self, primitive: AdjacentNormalDevicePrimitive[D, I, P],
             context: PredicateContext[QueryT], arithmetic: Arithmetic) -> WarpFunction[[QueryT, I], bool]: ...
    @staticmethod
    def with_adjacent_normals(ops: AdjacentNormalOps[I]) -> _ExplicitSilhouette[I]: ...


class _ExplicitSilhouette(Generic[I]):
    native: NativeHeaders | None
    def bind(self, primitive: DevicePrimitiveSpec[D, I, P],
             context: PredicateContext[QueryT], arithmetic: Arithmetic) -> WarpFunction[[QueryT, I], bool]: ...


def projected_euclidean(space: SpaceSpec[PointT], Geometry: WarpType[DeviceDataT],
                        load: WarpFunction[[DeviceDataT, int], ItemT],
                        closest: WarpFunction[[PointT, ItemT], PointT], *, arithmetic: Arithmetic = FP32,
                        native: NativeHeaders | None = ...) -> EuclideanOps[DeviceDataT, ItemT, PointT, PointT]: ...
def point_euclidean(space: SpaceSpec[PointT], Geometry: WarpType[DeviceDataT],
                    load: WarpFunction[[DeviceDataT, int], ItemT],
                    closest: WarpFunction[[PointT, ItemT], PointT],
                    bounds: WarpFunction[[ItemT], tuple[wp.vec3, wp.vec3]], *,
                    arithmetic: Arithmetic = FP32) -> EuclideanOps[DeviceDataT, ItemT, PointT, PointT]: ...
def slot_evaluator(Query: WarpType[QueryT], Geometry: WarpType[DeviceDataT],
                   load: WarpFunction[[DeviceDataT, int], ItemT],
                   evaluate_item: WarpFunction[[QueryT, ItemT, float], tuple[CandidateT, float]]) -> WarpFunction[[QueryT, DeviceDataT, int, float], tuple[CandidateT, float]]: ...
def point_finalizer(Query: WarpType[QueryT], Geometry: WarpType[DeviceDataT],
                    Point: WarpType[PointT]) -> WarpFunction[[QueryT, DeviceDataT, PointT], PointT]: ...
