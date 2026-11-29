from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar, overload
import jax
from jax.typing import ArrayLike
import warp as wp
from sengi.bvh.device_tree import DeviceTree
from sengi.warp.native import NativeHeaders
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, WarpRef, WarpType
from sengi.warp.launch import ArrayQuery, BoundQuery
from sengi.metrics.nearest import Euclidean, EuclideanPrimitive, EuclideanPrimitiveSpec, Metric, MetricOps, Predicate
from sengi.bvh.index import IndexData, IndexSpec

Pr = TypeVar("Pr", bound=DevicePrimitiveSpec[Any, Any, Any])
CandidateT = TypeVar("CandidateT")
HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
QueryT = TypeVar("QueryT")
StateT = TypeVar("StateT")
ResultT = TypeVar("ResultT")

@dataclass(frozen=True)
class RadiusAccumulator(Generic[QueryT, ItemT, PointT, StateT, ResultT]):
    state_type: WarpType[StateT]
    initialize: WarpFunction[[QueryT, float], StateT]
    update: WarpFunction[[QueryT, ItemT, PointT, float, int, WarpRef[StateT]], None]
    finish: WarpFunction[[StateT], ResultT]
    native: NativeHeaders | None = None

class RadiusQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT]):
    device: WarpFunction[[QueryT, float, DeviceTree, DeviceDataT], tuple[int, int]]
    ops: MetricOps[QueryT, DeviceDataT, ItemT, Any, PointT]
    mode: str
    def __call__(self, data: IndexData[HostDataT], queries: ArrayLike,
                 radius: ArrayLike) -> tuple[jax.Array, jax.Array]: ...

class RadiusReduction(BoundQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]):
    device: WarpFunction[[QueryT, float, DeviceTree, DeviceDataT], tuple[ResultT, int]]
    ops: MetricOps[QueryT, DeviceDataT, ItemT, Any, PointT]
    mode: str

@overload
def bind(spec: IndexSpec[EuclideanPrimitiveSpec[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]],
                metric: Euclidean | None = ..., *,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPrimitiveSpec[HostDataT, DeviceDataT, ItemT, CandidateT, PointT], PointT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[EuclideanPrimitiveSpec[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]],
                metric: Euclidean | None = ..., *,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPrimitiveSpec[HostDataT, DeviceDataT, ItemT, CandidateT, PointT], PointT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]],
                metric: Metric[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT], QueryT, DeviceDataT, ItemT, CandidateT, PointT], *,
                predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT], QueryT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, QueryT]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]],
                metric: Metric[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT], QueryT, DeviceDataT, ItemT, CandidateT, PointT], *,
                predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT], QueryT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[QueryT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]],
                metric: None = ..., *,
                evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT], PointT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]],
                metric: None = ..., *,
                evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT], PointT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: IndexSpec[EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT]],
                metric: Euclidean | None = ..., *,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT], PointT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[Any, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT]],
                metric: Euclidean | None = ..., *,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPrimitive[DeviceDataT, ItemT, CandidateT, PointT], PointT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[Any, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: IndexSpec[Pr],
                metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *,
                predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[Any, DeviceDataT, ItemT, PointT, QueryT]: ...

@overload
def bind(spec: IndexSpec[Pr],
                metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *,
                predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[QueryT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[Any, DeviceDataT, ItemT, PointT, QueryT, ResultT]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]],
                metric: None = ..., *,
                evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[DevicePrimitiveSpec[DeviceDataT, ItemT, PointT], PointT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[Any, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]],
                metric: None = ..., *,
                evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[DevicePrimitiveSpec[DeviceDataT, ItemT, PointT], PointT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[Any, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...
