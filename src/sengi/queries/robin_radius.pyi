"""Typed Robin radius queries and policies."""
from typing import Any, Generic, Protocol, TypeVar, overload, runtime_checkable

import jax
from jax.typing import ArrayLike

from sengi.boundary.data import BoundaryAdapter, BoundaryPrimitive, BoundaryCoreData, SilhouetteData
from sengi.boundary.robin import CoefficientMeta, RobinData, RobinOps
from sengi.bvh.device_tree import DeviceTree
from sengi.bvh.index import IndexSpec
from sengi.metrics.nearest import Euclidean, Metric
from sengi.warp.contracts import PrimitiveSpec, WarpFunction
from sengi.warp.launch import ArrayQuery
from sengi.warp.native import NativeHeaderProvider


H = TypeVar("H")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
P = TypeVar("P")
Q = TypeVar("Q")
CH = TypeVar("CH")
CD = TypeVar("CD")
FH = TypeVar("FH")
FD = TypeVar("FD")
FI = TypeVar("FI")


@runtime_checkable
class RobinPolicy(NativeHeaderProvider, Protocol[D, ItemT, P, Q, CD, FD]):
    def bind(self, primitive: PrimitiveSpec[H, D, ItemT, P], metric: Metric[PrimitiveSpec[H, D, ItemT, P], Q, D, ItemT, Any, P]) -> RobinOps[Q, D, ItemT, CD, FD]: ...

@runtime_checkable
class RobinMetric(NativeHeaderProvider, Protocol[D, ItemT, P, Q, CD, FD]):
    def bind_robin(self, primitive: PrimitiveSpec[H, D, ItemT, P]) -> RobinOps[Q, D, ItemT, CD, FD]: ...


class RobinQuery(ArrayQuery, Generic[H, D, ItemT, Q, CH, CD, FH, FD]):
    device: WarpFunction[[Q, float, DeviceTree, D, CD, FD, CoefficientMeta], tuple[float, int]]
    ops: RobinOps[Q, D, ItemT, CD, FD]
    def __call__(self, metadata: RobinData[H, CH, FH],
                 queries: ArrayLike, cap: ArrayLike = ...
                 ) -> tuple[jax.Array, jax.Array]: ...


@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    policy: None = ..., *, metric: RobinMetric[D, ItemT, P, Q, CD, FD],
    core_host_type: type[CH], feature_host_type: type[FH],
    stack_capacity: int = ..., block_dim: int = ...
    ) -> RobinQuery[H, D, ItemT, Q, CH, CD, FH, FD]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    policy: None = ..., *, metric: RobinMetric[D, ItemT, P, Q, CD, FD],
    core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
    stack_capacity: int = ..., block_dim: int = ...
    ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    policy: None, metric: RobinMetric[D, ItemT, P, Q, CD, FD], *,
    core_host_type: type[CH], feature_host_type: type[FH],
    stack_capacity: int = ..., block_dim: int = ...
    ) -> RobinQuery[H, D, ItemT, Q, CH, CD, FH, FD]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    policy: None, metric: RobinMetric[D, ItemT, P, Q, CD, FD], *,
    core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
    stack_capacity: int = ..., block_dim: int = ...
    ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    policy: RobinOps[Q, D, ItemT, CD, FD] | RobinPolicy[D, ItemT, P, Q, CD, FD],
    metric: Metric[PrimitiveSpec[H, D, ItemT, P], Q, D, ItemT, Any, P] | None = ..., *, core_host_type: type[CH],
    feature_host_type: type[FH], stack_capacity: int = ...,
    block_dim: int = ...) -> RobinQuery[H, D, ItemT, Q, CH, CD, FH, FD]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    policy: RobinOps[Q, D, ItemT, CD, FD] | RobinPolicy[D, ItemT, P, Q, CD, FD],
    metric: Metric[PrimitiveSpec[H, D, ItemT, P], Q, D, ItemT, Any, P] | None = ..., *,
    core_host_type: type[BoundaryCoreData] = ..., feature_host_type: type[SilhouetteData] = ...,
    stack_capacity: int = ..., block_dim: int = ...
    ) -> RobinQuery[H, D, ItemT, Q, BoundaryCoreData, CD, SilhouetteData, FD]: ...
@overload
def bind(spec: IndexSpec[BoundaryPrimitive[H, D, ItemT, P, CH, CD, FH, FD, FI]],
    policy: None = ..., metric: Euclidean | None = ..., *,
    stack_capacity: int = ..., block_dim: int = ...
    ) -> RobinQuery[H, D, ItemT, P, CH, CD, FH, FD]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    policy: None = ..., metric: Euclidean | None = ..., *,
    adapter: BoundaryAdapter[H, D, ItemT, P, CH, CD, FH, FD, FI],
    stack_capacity: int = ..., block_dim: int = ...
    ) -> RobinQuery[H, D, ItemT, P, CH, CD, FH, FD]: ...
