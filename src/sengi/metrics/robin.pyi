"""Metric contracts and specialization for conservative Robin bounds."""
from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar, overload, runtime_checkable

import warp as wp

from sengi.util.precision import Arithmetic
from sengi.bvh.device_tree import DeviceTree
from sengi.metrics.nearest import MetricOps
from sengi.warp.contracts import (
    Capability, DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, WarpType,
    DeviceArray,
)
from sengi.util.headers import NativeHeaderProvider, NativeHeaders

H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")
C = TypeVar("C")
Q = TypeVar("Q")
CD = TypeVar("CD")
FD = TypeVar("FD")
PlanarData = TypeVar("PlanarData")
PlanarItem = TypeVar("PlanarItem")
PlanarCore = TypeVar("PlanarCore")
PlanarFeatures = TypeVar("PlanarFeatures")
SurfaceData = TypeVar("SurfaceData")
SurfaceItem = TypeVar("SurfaceItem")
SurfaceCore = TypeVar("SurfaceCore")
SurfaceFeatures = TypeVar("SurfaceFeatures")
PrIn = TypeVar("PrIn", contravariant=True)


class CoefficientMeta:
    primitive_bounds: DeviceArray[wp.vec2]
    node_bounds: DeviceArray[wp.vec2]


@runtime_checkable
class FeatureReferences(NativeHeaderProvider, Protocol[FD]):
    @property
    def offset_at(self) -> WarpFunction[[FD, int], int]: ...
    @property
    def count_at(self) -> WarpFunction[[FD, int], int]: ...
    @property
    def reference_at(self) -> WarpFunction[[FD, int], int]: ...


@dataclass(frozen=True)
class RadiusScores:
    """Use radii directly as traversal scores."""

    native = None


@dataclass(frozen=True)
class ConvertedScores:
    to_score: WarpFunction[[float], float]
    to_distance: WarpFunction[[float], float]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class CoarseNode(Generic[Q]):
    bound: WarpFunction[[Q, wp.vec3, wp.vec3, wp.vec2], float]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class DataNode(Generic[Q, D, CD, FD]):
    refine: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int], float]
    native: NativeHeaders | None = field(default=None, kw_only=True)

@dataclass(frozen=True)
class FusedNode(Generic[Q, D, CD, FD]):
    visit: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int, wp.vec3, wp.vec3, float],
                        tuple[float, float, bool, bool]]
    native: NativeHeaders | None = field(default=None, kw_only=True)

@dataclass(frozen=True)
class ResumableFusedNode(FusedNode[Q, D, CD, FD]):
    coarse: CoarseNode[Q]


@dataclass(frozen=True)
class ItemLeaf(Generic[Q, I]):
    bound: WarpFunction[[Q, I, float], float]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class RangeLeaf(Generic[Q, D, CD]):
    bound: WarpFunction[[Q, D, CD, CoefficientMeta, int, int, float], float]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class GeometryFeature(Generic[Q, FD]):
    bound: WarpFunction[[Q, wp.vec3, wp.vec3, wp.vec3, wp.vec3], float]
    read: WarpFunction[[FD, int], tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class DataFeature(Generic[Q, D, CD, FD]):
    bound: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int, int], float]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class RobinOps(Generic[Q, D, I, CD, FD]):
    """Static strategies for bounding Robin radii, including feature candidates."""
    query_type: WarpType[Q]
    query_shape: tuple[int, ...]
    core_type: WarpType[CD]
    feature_type: WarpType[FD]
    references: FeatureReferences[FD]
    valid: WarpFunction[[Q], bool]
    node: CoarseNode[Q] | DataNode[Q, D, CD, FD] | FusedNode[Q, D, CD, FD]
    leaf: ItemLeaf[Q, I] | RangeLeaf[Q, D, CD]
    feature: GeometryFeature[Q, FD] | DataFeature[Q, D, CD, FD]
    scores: RadiusScores | ConvertedScores = RadiusScores()
    native: NativeHeaders | None = None

@runtime_checkable
class RobinMetric(NativeHeaderProvider, Protocol[PrIn, Q, D, I, CD, FD]):
    def bind_robin(self, primitive: PrIn, arithmetic: Arithmetic) -> RobinOps[Q, D, I, CD, FD]: ...

def bind_robin_metric(primitive: PrIn, metric: RobinMetric[PrIn, Q, D, I, CD, FD],
                      arithmetic: Arithmetic) -> RobinOps[Q, D, I, CD, FD]: ...


@dataclass(frozen=True)
class ConeGeometry(Generic[FD]):
    angles: WarpFunction[[FD, int], wp.vec2]
    axis: WarpFunction[[FD, int], wp.vec3]
    radius: WarpFunction[[FD, int], float]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class PlanarCurve(Generic[FD]):
    """Planar line elements with cone metadata for node refinement."""
    cone: ConeGeometry[FD]


@dataclass(frozen=True)
class FlatSurfaceAssembly:
    """Metric-owned native templates to instantiate with the geometry policies."""
    range_leaf: str
    node_visit: str
    arithmetic: Arithmetic


class FlatSurfaceSpecializer(Protocol[P, D, CD, FD]):
    def __call__(self, assembly: FlatSurfaceAssembly,
                 ) -> tuple[WarpFunction[[wp.vec3, DeviceTree, D, CD, FD, CoefficientMeta, int,
                                          wp.vec3, wp.vec3, float], tuple[float, float, bool, bool]],
                            WarpFunction[[P, D, CD, CoefficientMeta, int, int, float], float]]: ...


@dataclass(frozen=True)
class FlatSurface(Generic[P, D, CD, FD]):
    """Flat faces that can specialize a metric's templates for their layout."""
    specialize: FlatSurfaceSpecializer[P, D, CD, FD]
    native: NativeHeaders | None = None


@dataclass(frozen=True)
class RobinGeometryOps(Generic[D, I, P, CD, FD]):
    core_type: WarpType[CD]
    feature_type: WarpType[FD]
    vertex_count: int
    load_face: WarpFunction[[D, int], I]
    vertex: WarpFunction[[I, int], P]
    normal: WarpFunction[[CD, int], P]
    model: PlanarCurve[FD] | FlatSurface[P, D, CD, FD]
    references: FeatureReferences[FD]
    feature_points: WarpFunction[[FD, int], tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]]
    native: NativeHeaders | None = None

    @overload
    def __init__(self: RobinGeometryOps[PlanarData, PlanarItem, wp.vec2, PlanarCore, PlanarFeatures],
                 core_type: WarpType[PlanarCore], feature_type: WarpType[PlanarFeatures], vertex_count: int,
                 load_face: WarpFunction[[PlanarData, int], PlanarItem],
                 vertex: WarpFunction[[PlanarItem, int], wp.vec2],
                 normal: WarpFunction[[PlanarCore, int], wp.vec2], model: PlanarCurve[PlanarFeatures],
                 references: FeatureReferences[PlanarFeatures],
                 feature_points: WarpFunction[[PlanarFeatures, int], tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]],
                 native: NativeHeaders | None = ...) -> None: ...
    @overload
    def __init__(self: RobinGeometryOps[SurfaceData, SurfaceItem, wp.vec3, SurfaceCore, SurfaceFeatures],
                 core_type: WarpType[SurfaceCore], feature_type: WarpType[SurfaceFeatures], vertex_count: int,
                 load_face: WarpFunction[[SurfaceData, int], SurfaceItem],
                 vertex: WarpFunction[[SurfaceItem, int], wp.vec3],
                 normal: WarpFunction[[SurfaceCore, int], wp.vec3], model: FlatSurface[wp.vec3, SurfaceData, SurfaceCore, SurfaceFeatures],
                 references: FeatureReferences[SurfaceFeatures],
                 feature_points: WarpFunction[[SurfaceFeatures, int], tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]],
                 native: NativeHeaders | None = ...) -> None: ...


@runtime_checkable
class _HasRobinGeometry(Protocol):
    @property
    def robin_geometry(self) -> RobinGeometryOps[Any, Any, Any, Any, Any]: ...


ROBIN_GEOMETRY = Capability(_HasRobinGeometry, lambda provider: provider.robin_geometry, RobinGeometryOps)


@runtime_checkable
class RobinGeometryDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P, CD, FD]):
    @property
    def robin_geometry(self) -> RobinGeometryOps[D, I, P, CD, FD]: ...


class RobinGeometryPrimitive(PrimitiveSpec[H, D, I, P], RobinGeometryDevicePrimitive[D, I, P, CD, FD],
                       Protocol[H, D, I, P, CD, FD]):
    """Host-packable provider of robin geometry operations."""


def bind_euclidean_robin(primitive: DevicePrimitiveSpec[D, I, P], nearest: MetricOps[P, D, I, C, P],
                         geometry: RobinGeometryOps[D, I, P, CD, FD], arithmetic: Arithmetic
                         ) -> RobinOps[P, D, I, CD, FD]: ...

