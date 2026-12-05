from dataclasses import dataclass
from typing import Any
import jax
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray
from sengi.metrics.nearest import EuclideanOps
from sengi.warp.contracts import CapabilityFamily, WarpFunction, WarpType
from sengi.primitives.points.types import PointsArrays2, PointsData2, PointItem2
from sengi.geometry.space import Space2
from sengi.primitives.points.types import PointsArrays3, PointsData3, PointItem3
from sengi.geometry.space import Space3
from sengi.warp.contracts import TraversalHints
from sengi.metrics.nearest import EndpointOps
from sengi.queries.region import RegionIntersectionPolicy

@dataclass(frozen=True)
class Points2:
    @property
    def space(self) -> Space2: ...

    @property
    def data_type(self) -> WarpType[PointsData2]: ...

    @property
    def item_type(self) -> WarpType[PointItem2]: ...

    @property
    def load(self) -> WarpFunction[[PointsData2, int], PointItem2]: ...

    @property
    def bounds_of_item(self) -> WarpFunction[[PointItem2], tuple[wp.vec3, wp.vec3]]: ...

    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[PointsData2, PointItem2, wp.vec2, wp.vec2]]: ...

    @property
    def native(self) -> None: ...

    @property
    def traversal_hints(self) -> TraversalHints: ...

    @property
    def endpoints(self) -> EndpointOps[PointItem2, wp.vec2]: ...

    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[PointsData2]]: ...

    def data(self, points: ArrayLike) -> PointsArrays2: ...
    def bounds(self, data: PointsArrays2) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
    def pack(self, data: PointsArrays2, ids: NDArray[np.integer[Any]] | jax.Array) -> PointsArrays2: ...

@dataclass(frozen=True)
class Points3:
    @property
    def space(self) -> Space3: ...

    @property
    def data_type(self) -> WarpType[PointsData3]: ...

    @property
    def item_type(self) -> WarpType[PointItem3]: ...

    @property
    def load(self) -> WarpFunction[[PointsData3, int], PointItem3]: ...

    @property
    def bounds_of_item(self) -> WarpFunction[[PointItem3], tuple[wp.vec3, wp.vec3]]: ...

    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[PointsData3, PointItem3, wp.vec3, wp.vec3]]: ...

    @property
    def native(self) -> None: ...

    @property
    def traversal_hints(self) -> TraversalHints: ...

    @property
    def endpoints(self) -> EndpointOps[PointItem3, wp.vec3]: ...

    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[PointsData3]]: ...

    def data(self, points: ArrayLike) -> PointsArrays3: ...
    def bounds(self, data: PointsArrays3) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
    def pack(self, data: PointsArrays3, ids: NDArray[np.integer[Any]] | jax.Array) -> PointsArrays3: ...
