from sengi.bvh.device_tree import DeviceTree
from dataclasses import dataclass
from typing import Generic, TypeVar, overload
import jax
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder
from sengi.util.precision import Arithmetic, FP32
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction
from sengi.warp.launch import BoundQuery
from sengi.boundary.data import BoundaryData, SilhouetteFeatureDevicePrimitive, SilhouetteFeatureOps, SilhouetteFeaturePrimitive
from sengi.metrics.nearest import EuclideanPrimitive
from sengi.queries.silhouette import SilhouetteQuery
from sengi.bvh.index import IndexSpec
H = TypeVar("H")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
P = TypeVar("P")
CH = TypeVar("CH")
FH = TypeVar("FH")
FD = TypeVar("FD")
FI = TypeVar("FI")
FC = TypeVar("FC")

@dataclass(frozen=True)
class StarRadiusQuery(BoundQuery, Generic[H, D, ItemT, P, CH, FH, FD, FI]):
    device: WarpFunction[[P, float, DeviceTree, FD], tuple[float, int]]
    silhouette: SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]
    def __call__(self, boundary: BoundaryData[H, CH, FH],
                 points: ArrayLike, cap: ArrayLike, *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array]: ...


@overload
def bind(spec: IndexSpec[SilhouetteFeaturePrimitive[H, D, ItemT, P, CH, FH, FD, FI, EuclideanPrimitive[FD, FI, FC, P]]], *, arithmetic: Arithmetic = FP32,
         features: None = ..., stack_capacity: int = ..., block_dim: int = ...
         ) -> StarRadiusQuery[H, D, ItemT, P, CH, FH, FD, FI]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], *, arithmetic: Arithmetic = FP32,
         features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, EuclideanPrimitive[FD, FI, FC, P]], stack_capacity: int = ..., block_dim: int = ...
         ) -> StarRadiusQuery[H, D, ItemT, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[SilhouetteFeatureDevicePrimitive[D, ItemT, P, H, CH, FH, FD, FI, EuclideanPrimitive[FD, FI, FC, P]]], *, arithmetic: Arithmetic = FP32,
         features: None = ..., stack_capacity: int = ..., block_dim: int = ...
         ) -> StarRadiusQuery[H, D, ItemT, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]], *, arithmetic: Arithmetic = FP32,
         features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, EuclideanPrimitive[FD, FI, FC, P]], stack_capacity: int = ..., block_dim: int = ...
         ) -> StarRadiusQuery[H, D, ItemT, P, CH, FH, FD, FI]: ...
