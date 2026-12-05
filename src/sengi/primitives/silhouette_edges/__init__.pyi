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
from sengi.primitives.silhouette_edges.types import SilhouetteEdgesArrays3, SilhouetteEdgesData3, SilhouetteItem3
from sengi.geometry.space import Space3
from sengi.metrics.nearest import AdjacentNormalOps
from sengi.metrics.nearest import EndpointOps

@dataclass(frozen=True)
class SilhouetteEdges3:
    @property
    def space(self) -> Space3: ...

    @property
    def data_type(self) -> WarpType[SilhouetteEdgesData3]: ...

    @property
    def item_type(self) -> WarpType[SilhouetteItem3]: ...

    @property
    def load(self) -> WarpFunction[[SilhouetteEdgesData3, int], SilhouetteItem3]: ...

    @property
    def bounds_of_item(self) -> WarpFunction[[SilhouetteItem3], tuple[wp.vec3, wp.vec3]]: ...

    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[SilhouetteEdgesData3, SilhouetteItem3, wp.vec3, wp.vec3]]: ...

    @property
    def native(self) -> NativeHeaders: ...

    @property
    def adjacent_normals(self) -> AdjacentNormalOps[SilhouetteItem3]: ...

    @property
    def endpoints(self) -> EndpointOps[SilhouetteItem3, wp.vec3]: ...

    def data(self, starts: ArrayLike, ends: ArrayLike, normal0: ArrayLike, normal1: ArrayLike) -> SilhouetteEdgesArrays3: ...
    def bounds(self, data: SilhouetteEdgesArrays3) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
    def pack(self, data: SilhouetteEdgesArrays3, ids: NDArray[np.integer[Any]] | jax.Array) -> SilhouetteEdgesArrays3: ...
