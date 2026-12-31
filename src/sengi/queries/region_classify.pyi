"""Typed exact closed-box query signatures."""
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, overload

import jax
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder

from sengi.util.precision import Arithmetic, FP32
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction
from sengi.warp.launch import ArrayQuery
from sengi.boundary.classification import ClassificationDevicePrimitive, ClassificationOps, ClassificationPrimitive
from sengi.bvh.device_tree import DeviceTree
from sengi.boundary.data import BoundaryCoreData, BoundaryData
from sengi.bvh.index import IndexSpec

from sengi.queries.region import RegionDevicePrimitive, RegionIntersectionPolicy, RegionPrimitive

HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
MetaT = TypeVar("MetaT")
HostMetaT = TypeVar("HostMetaT")


@dataclass(frozen=True)
class RegionClassifyQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, PointT, HostMetaT, MetaT]):
    device: WarpFunction[[PointT, PointT, DeviceTree, DeviceDataT, MetaT], tuple[int, int]]
    def __call__(self, boundary: BoundaryData[HostDataT, HostMetaT, Any],
                 lower: ArrayLike, upper: ArrayLike, *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array]: ...


class RegionClassificationDevicePrimitive(
    RegionDevicePrimitive[DeviceDataT, ItemT, PointT],
    ClassificationDevicePrimitive[DeviceDataT, ItemT, PointT, MetaT],
    Protocol[DeviceDataT, ItemT, PointT, MetaT],
):
    """Device provider of exact region and classification operations."""


class RegionClassificationPrimitive(
    RegionPrimitive[HostDataT, DeviceDataT, ItemT, PointT],
    ClassificationPrimitive[HostDataT, DeviceDataT, ItemT, PointT, MetaT],
    Protocol[HostDataT, DeviceDataT, ItemT, PointT, MetaT],
):
    """Provider of both closed-region and classification operations."""


@overload
def bind(spec: IndexSpec[RegionClassificationPrimitive[HostDataT, DeviceDataT, ItemT, PointT, MetaT]],
         region_policy: None = ..., classify_policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, HostMetaT, MetaT]: ...
@overload
def bind(spec: IndexSpec[RegionClassificationPrimitive[HostDataT, DeviceDataT, ItemT, PointT, MetaT]],
         region_policy: None = ..., classify_policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, BoundaryCoreData, MetaT]: ...
@overload
def bind(spec: IndexSpec[RegionPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
         region_policy: None, classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, HostMetaT, MetaT]: ...
@overload
def bind(spec: IndexSpec[RegionPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
         region_policy: None, classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, MetaT, MetaT]: ...
@overload
def bind(spec: IndexSpec[ClassificationPrimitive[HostDataT, DeviceDataT, ItemT, PointT, MetaT]],
         region_policy: RegionIntersectionPolicy[DeviceDataT], classify_policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, HostMetaT, MetaT]: ...
@overload
def bind(spec: IndexSpec[ClassificationPrimitive[HostDataT, DeviceDataT, ItemT, PointT, MetaT]],
         region_policy: RegionIntersectionPolicy[DeviceDataT], classify_policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, BoundaryCoreData, MetaT]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]],
         region_policy: RegionIntersectionPolicy[DeviceDataT], classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, HostMetaT, MetaT]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]],
         region_policy: RegionIntersectionPolicy[DeviceDataT], classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, MetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[RegionClassificationDevicePrimitive[DeviceDataT, ItemT, PointT, MetaT]],
         region_policy: None = ..., classify_policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, HostMetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[RegionClassificationDevicePrimitive[DeviceDataT, ItemT, PointT, MetaT]],
         region_policy: None = ..., classify_policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, BoundaryCoreData, MetaT]: ...

@overload
def bind(spec: IndexSpec[RegionDevicePrimitive[DeviceDataT, ItemT, PointT]],
         region_policy: None, classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, HostMetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[RegionPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
         region_policy: None = ..., *, arithmetic: Arithmetic = FP32, classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT],
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, HostMetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[RegionDevicePrimitive[DeviceDataT, ItemT, PointT]],
         region_policy: None, classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, MetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[RegionPrimitive[HostDataT, DeviceDataT, ItemT, PointT]],
         region_policy: None = ..., *, arithmetic: Arithmetic = FP32, classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT],
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[HostDataT, DeviceDataT, PointT, MetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[RegionDevicePrimitive[DeviceDataT, ItemT, PointT]],
         region_policy: None = ..., *, arithmetic: Arithmetic = FP32, classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT],
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, HostMetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[RegionDevicePrimitive[DeviceDataT, ItemT, PointT]],
         region_policy: None = ..., *, arithmetic: Arithmetic = FP32, classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT],
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, MetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[ClassificationDevicePrimitive[DeviceDataT, ItemT, PointT, MetaT]],
         region_policy: RegionIntersectionPolicy[DeviceDataT], classify_policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, HostMetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[ClassificationDevicePrimitive[DeviceDataT, ItemT, PointT, MetaT]],
         region_policy: RegionIntersectionPolicy[DeviceDataT], classify_policy: None = ..., *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, BoundaryCoreData, MetaT]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]],
         region_policy: RegionIntersectionPolicy[DeviceDataT], classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: type[HostMetaT],
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, HostMetaT, MetaT]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]],
         region_policy: RegionIntersectionPolicy[DeviceDataT], classify_policy: ClassificationOps[PointT, DeviceDataT, MetaT], *, arithmetic: Arithmetic = FP32,
         metadata_host_type: None = ...,
         stack_capacity: int = ..., block_dim: int = ...
         ) -> RegionClassifyQuery[Any, DeviceDataT, PointT, MetaT, MetaT]: ...
