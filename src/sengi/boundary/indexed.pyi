"""Typed host packing and device feature schemas for indexed boundaries."""
from dataclasses import dataclass
from typing import Any, Callable, Generic, Protocol, TypeVar

import numpy as np
import warp as wp
from jax.typing import ArrayLike

from sengi.boundary.data import BoundaryCore, BoundaryCoreData, FeatureSchema, SilhouetteData, SilhouetteMeta
from sengi.bvh.device_tree import DeviceTree, TreeData
from sengi.metrics.robin import CoefficientMeta, ConeGeometry, FlatSurfaceAssembly
from sengi.metrics.nearest import AdjacentNormalOps, EndpointOps, EuclideanOps
from sengi.warp.contracts import CapabilityFamily, SpaceSpec, WarpFunction, WarpType

H = TypeVar("H")
D = TypeVar("D")
P = TypeVar("P")

class IndexedBoundaryArrays(Protocol):
    @property
    def vertices(self) -> ArrayLike: ...
    @property
    def indices(self) -> ArrayLike: ...

def indexed_facets(data: IndexedBoundaryArrays, count: int, dimension: int, arity: int) -> np.ndarray: ...
def indexed_core(vertices: ArrayLike, indices: ArrayLike, normal: np.ndarray,
                 measure: np.ndarray, features: np.ndarray) -> BoundaryCoreData: ...
def indexed_silhouette(core: BoundaryCoreData, tree: TreeData,
                       feature_keys: Callable[[np.ndarray], Any]) -> SilhouetteData: ...

closed: WarpFunction[[BoundaryCore], bool]
feature_points: WarpFunction[[SilhouetteMeta, int], tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]]
INDEXED_CONE: ConeGeometry[SilhouetteMeta]
INDEXED_FEATURE_SCHEMA: FeatureSchema[SilhouetteData, SilhouetteMeta]

class SilhouetteFeature:
    index: int
    data: SilhouetteMeta

@dataclass(frozen=True)
class _FeaturePrimitive(Generic[P]):
    space: SpaceSpec[P]
    @property
    def native(self) -> None: ...
    @property
    def data_type(self) -> WarpType[SilhouetteMeta]: ...
    @property
    def item_type(self) -> WarpType[SilhouetteFeature]: ...
    @property
    def load(self) -> WarpFunction[[SilhouetteMeta, int], SilhouetteFeature]: ...
    @property
    def bounds_of_item(self) -> WarpFunction[[SilhouetteFeature], tuple[wp.vec3, wp.vec3]]: ...
    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[SilhouetteMeta, SilhouetteFeature, P, P]]: ...
    @property
    def endpoints(self) -> EndpointOps[SilhouetteFeature, P]: ...
    @property
    def adjacent_normals(self) -> AdjacentNormalOps[SilhouetteFeature]: ...

@dataclass(frozen=True)
class VertexFeatures(_FeaturePrimitive[wp.vec2]): ...
@dataclass(frozen=True)
class EdgeFeatures(_FeaturePrimitive[wp.vec3]): ...

@dataclass(frozen=True)
class Connectivity(Generic[H]):
    source_vertices: Callable[[H], ArrayLike]
    source_indices: Callable[[H], ArrayLike]
    packed_vertices: Callable[[H], ArrayLike]
    packed_indices: Callable[[H], ArrayLike]

def indexed_core_packer(connectivity: Connectivity[H]) -> Callable[[BoundaryCoreData, H, TreeData, H], BoundaryCoreData]: ...


def cyclic_edge_keys(face: np.ndarray) -> Any: ...
indexed_normal: WarpFunction[[BoundaryCore, int], wp.vec3]
def indexed_measure_weights(core: BoundaryCoreData) -> ArrayLike: ...
def specialize_indexed_surface(assembly: FlatSurfaceAssembly, geometry: WarpType[D],
                               policy: str) -> tuple[
    WarpFunction[[wp.vec3, DeviceTree, D, BoundaryCore, SilhouetteMeta, CoefficientMeta, int,
                  wp.vec3, wp.vec3, float], tuple[float, float, bool, bool]],
    WarpFunction[[wp.vec3, D, BoundaryCore, CoefficientMeta, int, int, float], float],
]: ...
