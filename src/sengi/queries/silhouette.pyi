from sengi.bvh.device_tree import DeviceTree
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, overload
import jax
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder
from sengi.util.precision import Arithmetic, FP32
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction
from sengi.warp.launch import BoundQuery
from sengi.boundary.data import BoundaryData, SilhouetteFeatureDevicePrimitive, SilhouetteFeatureOps, SilhouetteFeaturePrimitive
from sengi.metrics.nearest import EuclideanNormalDevicePrimitive, EuclideanPrimitive, Metric, Predicate
from sengi.queries.nearest import NearestQuery
from sengi.bvh.index import IndexSpec
H = TypeVar("H")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
P = TypeVar("P")
Q = TypeVar("Q")
CH = TypeVar("CH")
FH = TypeVar("FH")
FD = TypeVar("FD")
FI = TypeVar("FI")
EuclideanFeature = TypeVar("EuclideanFeature", bound=EuclideanPrimitive[Any, Any, Any, Any])
NormalFeature = TypeVar("NormalFeature", bound=EuclideanNormalDevicePrimitive[Any, Any, Any, Any])
FP = TypeVar("FP", bound=DevicePrimitiveSpec[Any, Any, Any])

@dataclass(frozen=True)
class SilhouetteQuery(BoundQuery, Generic[H, D, ItemT, P, Q, CH, FH, FD, FI]):
    device: WarpFunction[[Q, float, DeviceTree, FD], tuple[P, float, int, int]]
    query: NearestQuery[FH, FD, FI, P, Q]
    def __call__(self, boundary: BoundaryData[H, CH, FH],
                 queries: ArrayLike, max_distance: ArrayLike = ..., *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def bind(spec: IndexSpec[SilhouetteFeaturePrimitive[H, D, ItemT, P, CH, FH, FD, FI, NormalFeature]], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         features: None = ...,
         predicate: Predicate[NormalFeature, P, FI],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, NormalFeature],
         predicate: Predicate[NormalFeature, P, FI],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[SilhouetteFeatureDevicePrimitive[D, ItemT, P, H, CH, FH, FD, FI, NormalFeature]], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         features: None = ...,
         predicate: Predicate[NormalFeature, P, FI],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, NormalFeature],
         predicate: Predicate[NormalFeature, P, FI],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[SilhouetteFeaturePrimitive[H, D, ItemT, P, CH, FH, FD, FI, EuclideanFeature]], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         features: None = ...,
         predicate: WarpFunction[[P, FI], bool] | Predicate[EuclideanFeature, P, FI] | None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[SilhouetteFeaturePrimitive[H, D, ItemT, P, CH, FH, FD, FI, FP]], metric: Metric[FP, Q, FD, FI, Any, P], *, arithmetic: Arithmetic = FP32,
         features: None = ...,
         predicate: WarpFunction[[Q, FI], bool] | Predicate[FP, Q, FI] | None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, Q, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, EuclideanFeature],
         predicate: WarpFunction[[P, FI], bool] | Predicate[EuclideanFeature, P, FI] | None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], metric: Metric[FP, Q, FD, FI, Any, P], *, arithmetic: Arithmetic = FP32,
         features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, FP],
         predicate: WarpFunction[[Q, FI], bool] | Predicate[FP, Q, FI] | None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, Q, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[SilhouetteFeatureDevicePrimitive[D, ItemT, P, H, CH, FH, FD, FI, EuclideanFeature]], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         features: None = ...,
         predicate: WarpFunction[[P, FI], bool] | Predicate[EuclideanFeature, P, FI] | None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[SilhouetteFeatureDevicePrimitive[D, ItemT, P, H, CH, FH, FD, FI, FP]], metric: Metric[FP, Q, FD, FI, Any, P], *, arithmetic: Arithmetic = FP32,
         features: None = ...,
         predicate: WarpFunction[[Q, FI], bool] | Predicate[FP, Q, FI] | None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, Q, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, EuclideanFeature],
         predicate: WarpFunction[[P, FI], bool] | Predicate[EuclideanFeature, P, FI] | None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, FH, FD, FI]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]], metric: Metric[FP, Q, FD, FI, Any, P], *, arithmetic: Arithmetic = FP32,
         features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, FP],
         predicate: WarpFunction[[Q, FI], bool] | Predicate[FP, Q, FI] | None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> SilhouetteQuery[H, D, ItemT, P, Q, CH, FH, FD, FI]: ...
