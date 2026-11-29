from sengi.bvh.device_tree import DeviceTree
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, overload
import jax
from jax.typing import ArrayLike
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction
from sengi.warp.launch import BoundQuery
from sengi.boundary.data import BoundaryAdapter, BoundaryData, BoundaryPrimitive
from sengi.metrics.nearest import Metric
from sengi.queries.nearest import NearestQuery
from sengi.bvh.index import IndexSpec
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

@dataclass(frozen=True)
class SilhouetteQuery(BoundQuery, Generic[H, D, ItemT, P, Q, CH, CD, FH, FD, FI]):
    device: WarpFunction[[Q, float, DeviceTree, FD], tuple[P, float, int, int]]
    query: NearestQuery[FH, FD, FI, P, Q]
    def __call__(self, boundary: BoundaryData[H, CH, FH],
                 queries: ArrayLike, max_distance: ArrayLike = ...
                 ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], metric: None = ..., *,
    adapter: BoundaryAdapter[H, D, ItemT, P, CH, CD, FH, FD, FI],
    stack_capacity: int = ..., block_dim: int = ...
    ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, CD, FH, FD, FI]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]], metric: Metric[DevicePrimitiveSpec[FD, FI, P], Q, FD, FI, Any, P], *,
    adapter: BoundaryAdapter[H, D, ItemT, P, CH, CD, FH, FD, FI],
    stack_capacity: int = ..., block_dim: int = ...
    ) -> SilhouetteQuery[H, D, ItemT, P, Q, CH, CD, FH, FD, FI]: ...
@overload
def bind(spec: IndexSpec[BoundaryPrimitive[H, D, ItemT, P, CH, CD, FH, FD, FI]], metric: None = ..., *,
    adapter: None = ..., stack_capacity: int = ..., block_dim: int = ...
    ) -> SilhouetteQuery[H, D, ItemT, P, P, CH, CD, FH, FD, FI]: ...
@overload
def bind(spec: IndexSpec[BoundaryPrimitive[H, D, ItemT, P, CH, CD, FH, FD, FI]], metric: Metric[DevicePrimitiveSpec[FD, FI, P], Q, FD, FI, Any, P], *,
    adapter: None = ..., stack_capacity: int = ..., block_dim: int = ...
    ) -> SilhouetteQuery[H, D, ItemT, P, Q, CH, CD, FH, FD, FI]: ...
