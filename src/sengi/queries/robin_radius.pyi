"""Typed Robin radius queries and policies."""
from typing import Any, Generic, TypeVar, overload

import jax
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder

from sengi.util.precision import Arithmetic, FP32
from sengi.boundary.data import BoundaryCoreData, SilhouetteData
from sengi.boundary.robin import RobinData
from sengi.metrics.robin import CoefficientMeta, RobinMetric, RobinOps
from sengi.bvh.device_tree import DeviceTree
from sengi.bvh.index import DeviceIndexSpec, HostIndexSpec, IndexSpec
from sengi.metrics.nearest import Euclidean, EuclideanRobinPrimitive, EuclideanRobinPrimitiveSpec
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction
from sengi.warp.launch import ArrayQuery


H = TypeVar("H")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
P = TypeVar("P")
Q = TypeVar("Q")
CH = TypeVar("CH")
CD = TypeVar("CD")
FH = TypeVar("FH")
FD = TypeVar("FD")


C = TypeVar("C")
Pr = TypeVar("Pr", bound=DevicePrimitiveSpec[Any, Any, Any])


class RobinQuery(ArrayQuery, Generic[H, D, ItemT, Q, CH, CD, FH, FD]):
    device: WarpFunction[[Q, float, DeviceTree, D, CD, FD, CoefficientMeta], tuple[float, int]]
    ops: RobinOps[Q, D, ItemT, CD, FD]
    def __call__(self, metadata: RobinData[H, CH, FH],
                 queries: ArrayLike, cap: ArrayLike = ..., *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array]: ...


@overload
def bind(spec: IndexSpec[EuclideanRobinPrimitiveSpec[H, D, ItemT, C, P, CD, FD]],
         policy: None = ..., metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, P, CH, CD, FH, FD]: ...

@overload
def bind(spec: IndexSpec[EuclideanRobinPrimitiveSpec[H, D, ItemT, C, P, CD, FD]],
         policy: None = ..., metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, P, CH, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: IndexSpec[EuclideanRobinPrimitiveSpec[H, D, ItemT, C, P, CD, FD]],
         policy: None = ..., metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, P, BoundaryCoreData, CD, FH, FD]: ...

@overload
def bind(spec: IndexSpec[EuclideanRobinPrimitiveSpec[H, D, ItemT, C, P, CD, FD]],
         policy: None = ..., metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, P, BoundaryCoreData, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: IndexSpec[EuclideanRobinPrimitive[D, ItemT, C, P, CD, FD]],
         policy: None = ..., metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, P, CH, CD, FH, FD]: ...

@overload
def bind(spec: IndexSpec[EuclideanRobinPrimitive[D, ItemT, C, P, CD, FD]],
         policy: None = ..., metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, P, CH, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: IndexSpec[EuclideanRobinPrimitive[D, ItemT, C, P, CD, FD]],
         policy: None = ..., metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, P, BoundaryCoreData, CD, FH, FD]: ...

@overload
def bind(spec: IndexSpec[EuclideanRobinPrimitive[D, ItemT, C, P, CD, FD]],
         policy: None = ..., metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, P, BoundaryCoreData, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: HostIndexSpec[Pr, D, ItemT, Any, H], policy: None = ..., *, arithmetic: Arithmetic = FP32, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD],
         core_host_type: type[CH], feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, CH, CD, FH, FD]: ...

@overload
def bind(spec: HostIndexSpec[Pr, D, ItemT, Any, H], policy: None = ..., *, arithmetic: Arithmetic = FP32, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD],
         core_host_type: type[CH], feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, CH, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: HostIndexSpec[Pr, D, ItemT, Any, H], policy: None = ..., *, arithmetic: Arithmetic = FP32, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD],
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, FH, FD]: ...

@overload
def bind(spec: HostIndexSpec[Pr, D, ItemT, Any, H], policy: None = ..., *, arithmetic: Arithmetic = FP32, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD],
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: HostIndexSpec[Pr, D, ItemT, Any, H], policy: None, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD], *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, CH, CD, FH, FD]: ...

@overload
def bind(spec: HostIndexSpec[Pr, D, ItemT, Any, H], policy: None, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD], *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, CH, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: HostIndexSpec[Pr, D, ItemT, Any, H], policy: None, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD], *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, FH, FD]: ...

@overload
def bind(spec: HostIndexSpec[Pr, D, ItemT, Any, H], policy: None, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD], *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, D, ItemT, Any], policy: None = ..., *, arithmetic: Arithmetic = FP32, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD],
         core_host_type: type[CH], feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, CH, CD, FH, FD]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, D, ItemT, Any], policy: None = ..., *, arithmetic: Arithmetic = FP32, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD],
         core_host_type: type[CH], feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, CH, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, D, ItemT, Any], policy: None = ..., *, arithmetic: Arithmetic = FP32, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD],
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, BoundaryCoreData, CD, FH, FD]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, D, ItemT, Any], policy: None = ..., *, arithmetic: Arithmetic = FP32, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD],
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, D, ItemT, Any], policy: None, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD], *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, CH, CD, FH, FD]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, D, ItemT, Any], policy: None, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD], *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, CH, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, D, ItemT, Any], policy: None, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD], *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, BoundaryCoreData, CD, FH, FD]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, D, ItemT, Any], policy: None, metric: RobinMetric[Pr, Q, D, ItemT, CD, FD], *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], policy: RobinOps[Q, D, ItemT, CD, FD], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, CH, CD, FH, FD]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], policy: RobinOps[Q, D, ItemT, CD, FD], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, CH, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], policy: RobinOps[Q, D, ItemT, CD, FD], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, FH, FD]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], policy: RobinOps[Q, D, ItemT, CD, FD], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]], policy: RobinOps[Q, D, ItemT, CD, FD], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, CH, CD, FH, FD]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]], policy: RobinOps[Q, D, ItemT, CD, FD], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[CH], feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, CH, CD, SilhouetteData, FD]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]], policy: RobinOps[Q, D, ItemT, CD, FD], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[FH],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, BoundaryCoreData, CD, FH, FD]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]], policy: RobinOps[Q, D, ItemT, CD, FD], metric: None = ..., *, arithmetic: Arithmetic = FP32,
         core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RobinQuery[Any, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...
