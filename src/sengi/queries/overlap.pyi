"""Primitive-AABB overlap signatures; box shapes are checked at runtime."""
from typing import Any, Generic, TypeVar, overload

import jax
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder

from sengi.util.precision import Arithmetic, FP32
from sengi.warp.launch import ArrayQuery
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction
from sengi.bvh.index import IndexData, IndexSpec

HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")


class OverlapQuery(ArrayQuery, Generic[HostDataT]):
    device: WarpFunction[..., tuple[int, int]]
    def __call__(self, data: IndexData[HostDataT], lower: ArrayLike,
                 upper: ArrayLike, *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array]: ...


@overload
def bind(spec: IndexSpec[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]], *, arithmetic: Arithmetic = FP32,
                 stack_capacity: int = ..., block_dim: int = ...
                 ) -> OverlapQuery[HostDataT]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]], *, arithmetic: Arithmetic = FP32,
                 stack_capacity: int = ..., block_dim: int = ...
                 ) -> OverlapQuery[Any]: ...
