"""Typed exact closed-box query signatures."""
from dataclasses import dataclass
from typing import Any, Generic, Literal, Protocol, TypeVar, overload, runtime_checkable

import jax
import warp as wp
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder

from sengi.util.precision import Arithmetic, FP32
from sengi.util.headers import NativeHeaders
from sengi.warp.contracts import CapabilityFamily, Capability, DevicePrimitiveSpec, PrimitiveSpec, WarpFunction
from sengi.warp.launch import ArrayQuery
from sengi.bvh.device_tree import DeviceTree
from sengi.bvh.index import IndexData, IndexSpec

HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")

@dataclass(frozen=True)
class RegionIntersectionPolicy(Generic[DeviceDataT]):
    intersects: WarpFunction[[DeviceDataT, int, wp.vec3, wp.vec3], bool]
    native: NativeHeaders | None = None

H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")

@runtime_checkable
class _HasRegion(Protocol):
    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[Any]]: ...


REGION = Capability(_HasRegion, lambda provider: provider.region, RegionIntersectionPolicy)


@runtime_checkable
class RegionDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P]):
    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[D]]: ...


class RegionPrimitive(PrimitiveSpec[H, D, I, P], RegionDevicePrimitive[D, I, P],
                       Protocol[H, D, I, P]):
    """Host-packable provider of region operations."""


@dataclass(frozen=True)
class RegionQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, PointT]):
    mode: str
    device: WarpFunction[[PointT, PointT, DeviceTree, DeviceDataT], tuple[int, int]]
    def __call__(self, data: IndexData[HostDataT], lower: ArrayLike,
                 upper: ArrayLike, *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array]: ...


@overload
def bind(spec: IndexSpec[RegionPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
         policy: None = ..., *, arithmetic: Arithmetic = FP32, mode: Literal["any", "count"] = ...,
         count_limit: int | None = ..., stack_capacity: int = ...,
         block_dim: int = ...) -> RegionQuery[HostDataT, DeviceDataT, PointT]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]],
         policy: RegionIntersectionPolicy[DeviceDataT], *, arithmetic: Arithmetic = FP32, mode: Literal["any", "count"] = ...,
         count_limit: int | None = ..., stack_capacity: int = ...,
         block_dim: int = ...) -> RegionQuery[HostDataT, DeviceDataT, PointT]: ...
@overload
def bind(spec: IndexSpec[RegionDevicePrimitive[DeviceDataT, ItemT, PointT]],
         policy: None = ..., *, arithmetic: Arithmetic = FP32, mode: Literal["any", "count"] = ...,
         count_limit: int | None = ..., stack_capacity: int = ...,
         block_dim: int = ...) -> RegionQuery[Any, DeviceDataT, PointT]: ...
@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]],
         policy: RegionIntersectionPolicy[DeviceDataT], *, arithmetic: Arithmetic = FP32, mode: Literal["any", "count"] = ...,
         count_limit: int | None = ..., stack_capacity: int = ...,
         block_dim: int = ...) -> RegionQuery[Any, DeviceDataT, PointT]: ...
