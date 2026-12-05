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
from sengi.primitives.triangles.types import TrianglesArrays3, TrianglesData3, TriangleItem3
from sengi.geometry.space import Space3
from sengi.warp.contracts import TraversalHints
from sengi.boundary.classification import ClassificationOps
from sengi.boundary.sampling import MeasureOps
from sengi.queries.region import RegionIntersectionPolicy
from sengi.queries.domain import SingleRayOps
from sengi.boundary.indexed import EdgeFeatures, SilhouetteFeature
from sengi.boundary.data import BoundaryPreparationOps
from sengi.boundary.data import ConePredicateFeatures
from sengi.boundary.data import BoundaryCore
from sengi.boundary.data import BoundaryCoreData
from sengi.boundary.data import SilhouetteData
from sengi.boundary.data import SilhouetteMeta
from sengi.metrics.robin import RobinGeometryOps

@dataclass(frozen=True)
class Triangles3:
    @property
    def space(self) -> Space3: ...

    @property
    def data_type(self) -> WarpType[TrianglesData3]: ...

    @property
    def item_type(self) -> WarpType[TriangleItem3]: ...

    @property
    def load(self) -> WarpFunction[[TrianglesData3, int], TriangleItem3]: ...

    @property
    def bounds_of_item(self) -> WarpFunction[[TriangleItem3], tuple[wp.vec3, wp.vec3]]: ...

    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[TrianglesData3, TriangleItem3, wp.vec3, wp.vec3]]: ...

    @property
    def native(self) -> NativeHeaders: ...

    @property
    def traversal_hints(self) -> TraversalHints: ...

    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[TrianglesData3]]: ...

    @property
    def ray(self) -> CapabilityFamily[SingleRayOps[TrianglesData3]]: ...

    @property
    def boundary_preparation(self) -> BoundaryPreparationOps[TrianglesArrays3, BoundaryCoreData]: ...

    @property
    def silhouette_features(self) -> ConePredicateFeatures[TrianglesArrays3, BoundaryCoreData, SilhouetteData, SilhouetteMeta, SilhouetteFeature, wp.vec3, EdgeFeatures]: ...

    @property
    def classification(self) -> CapabilityFamily[ClassificationOps[wp.vec3, TrianglesData3, BoundaryCore]]: ...

    @property
    def measure(self) -> CapabilityFamily[MeasureOps[TriangleItem3, wp.vec3, BoundaryCoreData]]: ...

    @property
    def robin_geometry(self) -> RobinGeometryOps[TrianglesData3, TriangleItem3, wp.vec3, BoundaryCore, SilhouetteMeta]: ...

    def indexed(self, vertices: ArrayLike, faces: ArrayLike) -> TrianglesArrays3: ...
    def bounds(self, data: TrianglesArrays3) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
    def pack(self, data: TrianglesArrays3, ids: NDArray[np.integer[Any]] | jax.Array) -> TrianglesArrays3: ...
