from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray

from sengi.geometry.space import Space2
from sengi.metrics.nearest import EuclideanOps
from sengi.primitives.discs.types import DiscItem2, DiscsArrays2, DiscsData2
from sengi.queries.domain import SingleRayOps
from sengi.queries.region import RegionIntersectionPolicy
from sengi.warp.contracts import CapabilityFamily, WarpFunction, WarpType

@dataclass(frozen=True)
class Discs2:
    @property
    def space(self) -> Space2: ...
    @property
    def data_type(self) -> WarpType[DiscsData2]: ...
    @property
    def item_type(self) -> WarpType[DiscItem2]: ...
    @property
    def load(self) -> WarpFunction[[DiscsData2, int], DiscItem2]: ...
    @property
    def bounds_of_item(self) -> WarpFunction[[DiscItem2], tuple[wp.vec3, wp.vec3]]: ...
    @property
    def native(self) -> None: ...
    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[DiscsData2, DiscItem2, wp.vec2, wp.vec2]]: ...
    @property
    def ray(self) -> CapabilityFamily[SingleRayOps[DiscsData2]]: ...
    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[DiscsData2]]: ...

    def data(self, centers: ArrayLike, radii: ArrayLike) -> DiscsArrays2: ...
    def bounds(self, data: DiscsArrays2) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
    def pack(self, data: DiscsArrays2, ids: NDArray[np.integer[Any]] | jax.Array) -> DiscsArrays2: ...
