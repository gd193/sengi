"""Static classification callback and host/device metadata connections."""
from sengi.util.precision import Arithmetic, FP32
from sengi.bvh.device_tree import DeviceTree
from typing import Any, Generic, TypeVar, overload
import jax
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder
from sengi.boundary.data import BoundaryCoreData, BoundaryData
from sengi.boundary.classification import ClassificationOps, ClassificationPrimitive, ClassificationDevicePrimitive
from sengi.warp.launch import ArrayQuery
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction
from sengi.bvh.index import IndexSpec

H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")
M = TypeVar("M")
HM = TypeVar("HM")

class ClassifyQuery(ArrayQuery, Generic[H, D, I, P, HM, M]):
    device: WarpFunction[[P, DeviceTree, D, M], tuple[float, int]]
    policy: ClassificationOps[P, D, M]
    def __call__(self, boundary: BoundaryData[H, HM, Any], points: ArrayLike,
                 *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array]: ...

@overload
def bind(spec: IndexSpec[ClassificationPrimitive[H, D, I, P, M]], policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HM],
         stack_capacity: int = ..., block_dim: int = ...) -> ClassifyQuery[H, D, I, P, HM, M]: ...
@overload
def bind(spec: IndexSpec[ClassificationPrimitive[H, D, I, P, M]], policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...) -> ClassifyQuery[H, D, I, P, BoundaryCoreData, M]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, I, P]], policy: ClassificationOps[P, D, M], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HM],
         stack_capacity: int = ..., block_dim: int = ...) -> ClassifyQuery[H, D, I, P, HM, M]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, I, P]], policy: ClassificationOps[P, D, M], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...) -> ClassifyQuery[H, D, I, P, M, M]: ...

@overload
def bind(spec: IndexSpec[ClassificationDevicePrimitive[D, I, P, M]], policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HM],
         stack_capacity: int = ..., block_dim: int = ...) -> ClassifyQuery[Any, D, I, P, HM, M]: ...

@overload
def bind(spec: IndexSpec[ClassificationDevicePrimitive[D, I, P, M]], policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...) -> ClassifyQuery[Any, D, I, P, BoundaryCoreData, M]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, I, P]], policy: ClassificationOps[P, D, M], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HM],
         stack_capacity: int = ..., block_dim: int = ...) -> ClassifyQuery[Any, D, I, P, HM, M]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, I, P]], policy: ClassificationOps[P, D, M], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...) -> ClassifyQuery[Any, D, I, P, M, M]: ...
