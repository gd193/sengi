from dataclasses import dataclass
from typing import Any
import jax
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray
from sengi.metrics.nearest import EuclideanOps
from sengi.warp.contracts import CapabilityFamily, WarpFunction, WarpType
from sengi.util.headers import NativeHeaders
from sengi.primitives.segments.types import SegmentsArrays2, SegmentsData2, SegmentItem2
from sengi.geometry.space import Space2
from sengi.primitives.segments.types import SegmentsArrays3, SegmentsData3, SegmentItem3
from sengi.geometry.space import Space3
from sengi.metrics.nearest import EndpointOps
from sengi.boundary.classification import ClassificationOps
from sengi.boundary.sampling import MeasureOps
from sengi.queries.region import RegionIntersectionPolicy
from sengi.queries.domain import SingleRayOps
from sengi.boundary.indexed import VertexFeatures, SilhouetteFeature
from sengi.boundary.data import BoundaryPreparationOps
from sengi.boundary.data import ConePredicateFeatures
from sengi.boundary.data import BoundaryCore
from sengi.boundary.data import BoundaryCoreData
from sengi.boundary.data import SilhouetteData
from sengi.boundary.data import SilhouetteMeta
from sengi.metrics.robin import RobinGeometryOps

@dataclass(frozen=True)
class Segments2:
    @property
    def space(self) -> Space2: ...

    @property
    def data_type(self) -> WarpType[SegmentsData2]: ...

    @property
    def item_type(self) -> WarpType[SegmentItem2]: ...

    @property
    def load(self) -> WarpFunction[[SegmentsData2, int], SegmentItem2]: ...

    @property
    def bounds_of_item(self) -> WarpFunction[[SegmentItem2], tuple[wp.vec3, wp.vec3]]: ...

    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[SegmentsData2, SegmentItem2, wp.vec2, wp.vec2]]: ...

    @property
    def native(self) -> NativeHeaders: ...

    @property
    def endpoints(self) -> EndpointOps[SegmentItem2, wp.vec2]: ...

    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[SegmentsData2]]: ...

    @property
    def ray(self) -> CapabilityFamily[SingleRayOps[SegmentsData2]]: ...

    @property
    def boundary_preparation(self) -> BoundaryPreparationOps[SegmentsArrays2, BoundaryCoreData]: ...

    @property
    def silhouette_features(self) -> ConePredicateFeatures[SegmentsArrays2, BoundaryCoreData, SilhouetteData, SilhouetteMeta, SilhouetteFeature, wp.vec2, VertexFeatures]: ...

    @property
    def classification(self) -> CapabilityFamily[ClassificationOps[wp.vec2, SegmentsData2, BoundaryCore]]: ...

    @property
    def measure(self) -> CapabilityFamily[MeasureOps[SegmentItem2, wp.vec2, BoundaryCoreData]]: ...

    @property
    def robin_geometry(self) -> RobinGeometryOps[SegmentsData2, SegmentItem2, wp.vec2, BoundaryCore, SilhouetteMeta]: ...

    def data(self, starts: ArrayLike, ends: ArrayLike) -> SegmentsArrays2: ...
    def indexed(self, vertices: ArrayLike, indices: ArrayLike) -> SegmentsArrays2: ...
    def bounds(self, data: SegmentsArrays2) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
    def pack(self, data: SegmentsArrays2, ids: NDArray[np.integer[Any]] | jax.Array) -> SegmentsArrays2: ...

@dataclass(frozen=True)
class Segments3:
    @property
    def space(self) -> Space3: ...

    @property
    def data_type(self) -> WarpType[SegmentsData3]: ...

    @property
    def item_type(self) -> WarpType[SegmentItem3]: ...

    @property
    def load(self) -> WarpFunction[[SegmentsData3, int], SegmentItem3]: ...

    @property
    def bounds_of_item(self) -> WarpFunction[[SegmentItem3], tuple[wp.vec3, wp.vec3]]: ...

    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[SegmentsData3, SegmentItem3, wp.vec3, wp.vec3]]: ...

    @property
    def native(self) -> NativeHeaders: ...

    @property
    def endpoints(self) -> EndpointOps[SegmentItem3, wp.vec3]: ...

    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[SegmentsData3]]: ...

    def data(self, starts: ArrayLike, ends: ArrayLike) -> SegmentsArrays3: ...
    def indexed(self, vertices: ArrayLike, indices: ArrayLike) -> SegmentsArrays3: ...
    def bounds(self, data: SegmentsArrays3) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
    def pack(self, data: SegmentsArrays3, ids: NDArray[np.integer[Any]] | jax.Array) -> SegmentsArrays3: ...
