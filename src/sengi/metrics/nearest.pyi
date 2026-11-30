"""Statically bound metric operations in a common float32 score domain."""
from dataclasses import dataclass, field
from typing import Generic, Protocol, TypeVar, runtime_checkable

import warp as wp

from sengi.warp.contracts import (
    DevicePrimitiveSpec, PrimitiveSpec, TraversalHints, WarpFunction, WarpType, PointPair, SpaceSpec,
)
from sengi.warp.native import NativeHeaderProvider, NativeHeaders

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


@dataclass(frozen=True)
class NearestCallbacks(Generic[ItemT, PointT]):
    evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]]
    lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float]
    native: NativeHeaders | None = None

    def bind(self, primitive: DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]) -> MetricOps[PointT, DeviceDataT, ItemT, PointT, PointT]: ...

@dataclass(frozen=True)
class Euclidean:
    native: NativeHeaders | None = field(default=None, init=False)

    def bind(self, primitive: EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT]) -> MetricOps[PointT, DeviceDataT, ItemT, CandidateT, PointT]: ...

@dataclass(frozen=True)
class Angular:
    native: NativeHeaders | None = field(default=None, init=False)

    def bind(self, primitive: DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]) -> MetricOps[PointPair, DeviceDataT, ItemT, PointT, PointT]: ...

@dataclass(frozen=True)
class Silhouette:
    native: NativeHeaders | None = field(default=None, init=False)

    def bind(self, primitive: DevicePrimitiveSpec[DeviceDataT, ItemT, PointT],
             context: PredicateContext[QueryT]) -> WarpFunction[[QueryT, ItemT], bool]: ...

def projected_euclidean(space: SpaceSpec[PointT], Geometry: WarpType[DeviceDataT],
                        load: WarpFunction[[DeviceDataT, int], ItemT],
                        closest: WarpFunction[[PointT, ItemT], PointT]) -> EuclideanOps[DeviceDataT, ItemT, PointT, PointT]: ...
def slot_evaluator(Query: WarpType[QueryT], Geometry: WarpType[DeviceDataT],
                   load: WarpFunction[[DeviceDataT, int], ItemT],
                   evaluate_item: WarpFunction[[QueryT, ItemT, float], tuple[CandidateT, float]]) -> WarpFunction[[QueryT, DeviceDataT, int, float], tuple[CandidateT, float]]: ...
def point_finalizer(Query: WarpType[QueryT], Geometry: WarpType[DeviceDataT],
                    Point: WarpType[PointT]) -> WarpFunction[[QueryT, DeviceDataT, PointT], PointT]: ...
