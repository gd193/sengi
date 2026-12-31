"""Host specialization signatures; JAX arrays do not encode vector dimensions."""
from sengi.util.precision import Arithmetic, FP32
from sengi.bvh.device_tree import DeviceTree
from typing import Any, Generic, Literal, TypeVar, overload
import jax
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder
import warp as wp
from sengi.warp.launch import ArrayQuery, BoundQuery
from sengi.metrics.nearest import (
    Angular, EndpointNormalPrimitive, EndpointPrimitive, EuclideanNormalDevicePrimitive, EuclideanNormalPrimitive, Silhouette,
)
from sengi.warp.contracts import PointPair
from sengi.metrics.nearest import Euclidean, EuclideanPrimitive, Metric, MetricOps, Predicate
from sengi.warp.contracts import DevicePrimitiveSpec, WarpFunction, DeviceArray2D
from sengi.queries.results import IdPoint, IdPointResult, ResolvedResultBuilder, ResultPolicy
from sengi.bvh.index import DeviceIndexSpec, HostIndexSpec, IndexData, IndexSpec

Pr = TypeVar("Pr", bound=DevicePrimitiveSpec[Any, Any, Any])
EuclideanPr = TypeVar("EuclideanPr", bound=EuclideanPrimitive[Any, Any, Any, Any])
CandidateT = TypeVar("CandidateT")
HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
QueryT = TypeVar("QueryT")
ResultT = TypeVar("ResultT")

class KnnQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT]):
    device: WarpFunction[[QueryT, float, DeviceTree, DeviceDataT, DeviceArray2D[float], DeviceArray2D[int] | DeviceArray2D[PointT], int], tuple[int, int]]
    k: int
    return_points: bool
    ops: MetricOps[QueryT, DeviceDataT, ItemT, Any, PointT]
    def __call__(self, data: IndexData[HostDataT], queries: ArrayLike,
                 max_distance: ArrayLike = ..., *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]: ...

class SelectedKnnQuery(BoundQuery,
                       Generic[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]):
    device: WarpFunction[[QueryT, float, DeviceTree, DeviceDataT, DeviceArray2D[float], DeviceArray2D[ResultT], int], tuple[int, int]]
    result_policy: ResolvedResultBuilder[QueryT, ItemT, PointT, ResultT]
    ops: MetricOps[QueryT, DeviceDataT, ItemT, Any, PointT]
    k: int

def validate_batch_size(rows: int, k: int) -> None: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalPrimitive[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]],
             k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: ResultPolicy[PointT, ItemT, PointT, ResultT],
             predicate: Silhouette,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: IndexSpec[EndpointNormalPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
             k: int, metric: Angular, *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: ResultPolicy[PointPair, ItemT, PointT, ResultT],
             predicate: Silhouette,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointPair, ResultT]: ...

@overload
def bind(spec: IndexSpec[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
             k: int, metric: Angular, *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: ResultPolicy[PointPair, ItemT, PointT, ResultT],
             predicate: WarpFunction[[PointPair, ItemT], bool]
                            | Predicate[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT], PointPair, ItemT]
                            | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointPair, ResultT]: ...

@overload
def bind(spec: HostIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT, HostDataT],
             k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: ResultPolicy[PointT, ItemT, PointT, ResultT],
             predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalPrimitive[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]],
             k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: IdPoint,
             predicate: Silhouette,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT, IdPointResult[PointT]]: ...

@overload
def bind(spec: IndexSpec[EndpointNormalPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
             k: int, metric: Angular, *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: IdPoint,
             predicate: Silhouette,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointPair, IdPointResult[PointT]]: ...

@overload
def bind(spec: IndexSpec[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
             k: int, metric: Angular, *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: IdPoint,
             predicate: WarpFunction[[PointPair, ItemT], bool]
                            | Predicate[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT], PointPair, ItemT]
                            | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointPair, IdPointResult[PointT]]: ...

@overload
def bind(spec: HostIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT, HostDataT],
             k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: IdPoint,
             predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT, IdPointResult[PointT]]: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalPrimitive[HostDataT, DeviceDataT, ItemT, CandidateT, PointT]],
                 k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                 evaluate: None = ...,
                 lower_bound: None = ...,
                 predicate: Silhouette,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[EndpointNormalPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
                 k: int, metric: Angular, *, arithmetic: Arithmetic = FP32,
                 evaluate: None = ...,
                 lower_bound: None = ...,
                 predicate: Silhouette,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointPair]: ...

@overload
def bind(spec: IndexSpec[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
                 k: int, metric: Angular, *, arithmetic: Arithmetic = FP32,
                 evaluate: None = ...,
                 lower_bound: None = ...,
                 predicate: WarpFunction[[PointPair, ItemT], bool]
                            | Predicate[EndpointPrimitive[HostDataT, DeviceDataT, ItemT, PointT], PointPair, ItemT]
                            | None = ...,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointPair]: ...

@overload
def bind(spec: HostIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT, HostDataT],
                 k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                 evaluate: None = ...,
                 lower_bound: None = ...,
                 predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
             k: int, metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
             result_policy: ResultPolicy[QueryT, ItemT, PointT, ResultT],
             predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, QueryT, ResultT]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
             k: int, metric: None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
             lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
             result_policy: ResultPolicy[PointT, ItemT, PointT, ResultT],
             predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
             k: int, metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
             result_policy: IdPoint,
             predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, QueryT, IdPointResult[PointT]]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
             k: int, metric: None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
             lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
             result_policy: IdPoint,
             predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT, IdPointResult[PointT]]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
                 k: int, metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
                 predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[HostDataT, DeviceDataT, ItemT, PointT, QueryT]: ...

@overload
def bind(spec: HostIndexSpec[Pr, DeviceDataT, ItemT, PointT, HostDataT],
                 k: int, metric: None = ..., *, arithmetic: Arithmetic = FP32,
                 evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                 lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                 predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[HostDataT, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalDevicePrimitive[DeviceDataT, ItemT, CandidateT, PointT]],
             k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: ResultPolicy[PointT, ItemT, PointT, ResultT],
             predicate: Silhouette,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[Any, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: DeviceIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT],
             k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: ResultPolicy[PointT, ItemT, PointT, ResultT],
             predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[Any, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalDevicePrimitive[DeviceDataT, ItemT, CandidateT, PointT]],
             k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: IdPoint,
             predicate: Silhouette,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[Any, DeviceDataT, ItemT, PointT, PointT, IdPointResult[PointT]]: ...

@overload
def bind(spec: DeviceIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT],
             k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: None = ...,
             lower_bound: None = ...,
             result_policy: IdPoint,
             predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[Any, DeviceDataT, ItemT, PointT, PointT, IdPointResult[PointT]]: ...

@overload
def bind(spec: IndexSpec[EuclideanNormalDevicePrimitive[DeviceDataT, ItemT, CandidateT, PointT]],
                 k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                 evaluate: None = ...,
                 lower_bound: None = ...,
                 predicate: Silhouette,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[Any, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: DeviceIndexSpec[EuclideanPr, DeviceDataT, ItemT, PointT],
                 k: int, metric: Euclidean | None = ..., *, arithmetic: Arithmetic = FP32,
                 evaluate: None = ...,
                 lower_bound: None = ...,
                 predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[EuclideanPr, PointT, ItemT] | None = ...,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[Any, DeviceDataT, ItemT, PointT, PointT]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
             k: int, metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
             result_policy: ResultPolicy[QueryT, ItemT, PointT, ResultT],
             predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[Any, DeviceDataT, ItemT, PointT, QueryT, ResultT]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
             k: int, metric: None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
             lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
             result_policy: ResultPolicy[PointT, ItemT, PointT, ResultT],
             predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[Any, DeviceDataT, ItemT, PointT, PointT, ResultT]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
             k: int, metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
             result_policy: IdPoint,
             predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[Any, DeviceDataT, ItemT, PointT, QueryT, IdPointResult[PointT]]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
             k: int, metric: None = ..., *, arithmetic: Arithmetic = FP32,
             evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
             lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
             result_policy: IdPoint,
             predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
             stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
             packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: Literal[False] = ...
             ) -> SelectedKnnQuery[Any, DeviceDataT, ItemT, PointT, PointT, IdPointResult[PointT]]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
                 k: int, metric: Metric[Pr, QueryT, DeviceDataT, ItemT, CandidateT, PointT], *, arithmetic: Arithmetic = FP32,
                 predicate: WarpFunction[[QueryT, ItemT], bool] | Predicate[Pr, QueryT, ItemT] | None = ...,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[Any, DeviceDataT, ItemT, PointT, QueryT]: ...

@overload
def bind(spec: DeviceIndexSpec[Pr, DeviceDataT, ItemT, PointT],
                 k: int, metric: None = ..., *, arithmetic: Arithmetic = FP32,
                 evaluate: WarpFunction[[PointT, ItemT], tuple[PointT, float]],
                 lower_bound: WarpFunction[[PointT, wp.vec3, wp.vec3], float],
                 predicate: WarpFunction[[PointT, ItemT], bool] | Predicate[Pr, PointT, ItemT] | None = ...,
                 result_policy: None = ...,
                 stack_capacity: int = ..., block_dim: int = ..., cache_bounds: bool | None = ...,
                 packed_nodes: bool = ..., group_leaves: bool | None = ..., return_points: bool = ...
                 ) -> KnnQuery[Any, DeviceDataT, ItemT, PointT, PointT]: ...
