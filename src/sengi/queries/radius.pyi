from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar, overload
import jax
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder
import warp as wp
from sengi.util.precision import Arithmetic, FP32
from sengi.bvh.device_tree import DeviceTree
from sengi.util.headers import NativeHeaders
from sengi.warp.contracts import DevicePrimitiveSpec, WarpFunction, WarpRef, WarpType
from sengi.warp.launch import ArrayQuery, BoundQuery
from sengi.metrics.nearest import (
    Angular, EndpointNormalPrimitive, EndpointPrimitive, EuclideanNormalDevicePrimitive, EuclideanNormalPrimitive, Silhouette,
)
from sengi.warp.contracts import PointPair
from sengi.metrics.nearest import Euclidean, EuclideanPrimitive, Metric, MetricOps, Predicate
from sengi.bvh.index import DeviceIndexSpec, HostIndexSpec, IndexData, IndexSpec

Pr = TypeVar("Pr", bound=DevicePrimitiveSpec[Any, Any, Any])
EuclideanPr = TypeVar("EuclideanPr", bound=EuclideanPrimitive[Any, Any, Any, Any])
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
                 radius: ArrayLike, *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array]: ...

class RadiusReduction(BoundQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]):
    device: WarpFunction[[QueryT, float, DeviceTree, DeviceDataT], tuple[ResultT, int]]
    ops: MetricOps[QueryT, DeviceDataT, ItemT, Any, PointT]
    mode: str

@overload
def bind(spec: IndexSpec[EuclideanNormalPrimitive[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]],
                metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: Silhouette,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[EndpointNormalPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
                metric: Angular, *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: Silhouette,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, PointPair]: ...

@overload
def bind(spec: IndexSpec[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
                metric: Angular, *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointPair, ItemT], bool]
                            | Predicate[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT], PointPair, ItemT]
                            | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, PointPair]: ...

@overload
def bind(spec: HostIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT, HostDataT],
                metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalPrimitive[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]],
                metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: Silhouette,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: IndexSpec[EndpointNormalPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
                metric: Angular, *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: Silhouette,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointPair, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, PointPair, ResultT]: ...

@overload
def bind(spec: IndexSpec[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
                metric: Angular, *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointPair, ItemT], bool]
                            | Predicate[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT], PointPair, ItemT]
                            | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointPair, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, PointPair, ResultT]: ...

@overload
def bind(spec: HostIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT, HostDataT],
                metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
                metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
                predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, QueryT]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
                metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
                predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[QueryT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
                metric: None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
                metric: None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[HostDataT, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalDevicePrimitive[DeviceDataT, ItemT, CandidateT, PointT]],
                metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: Silhouette,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[Any, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: DeviceIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT],
                metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[Any, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalDevicePrimitive[DeviceDataT, ItemT, CandidateT, PointT]],
                metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: Silhouette,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[Any, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: DeviceIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT],
                metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: None = ...,
                lower_bound: None = ...,
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[Any, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
                metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
                predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[Any, DeviceDataT, ItemT, PointT, QueryT]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
                metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
                predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[QueryT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[Any, DeviceDataT, ItemT, PointT, QueryT, ResultT]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
                metric: None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
                mode: Literal["any", "count"] = ..., accumulator: None = ...,
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusQuery[Any, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
                metric: None = ..., *, arithmetic: Arithmetic = FP32,
                evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
                mode: Literal["accumulate"],
                accumulator: RadiusAccumulator[PointT, ItemT, PointT, StateT, ResultT],
                stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                packed_nodes: bool = ..., group_leaves: bool | None = ...
                ) -> RadiusReduction[Any, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...
