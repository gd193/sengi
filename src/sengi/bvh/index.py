"""Static query specialization and dynamic data for a binary BVH."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, Protocol, TypeVar

from .config import Config

if TYPE_CHECKING:
    import jax
    import numpy as np

    from sengi.bvh.device_tree import TreeData
    from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, SpaceSpec, WarpType

PrimitiveT = TypeVar("PrimitiveT", bound="DevicePrimitiveSpec[Any, Any, Any]", covariant=True)
GeometryT = TypeVar("GeometryT")
ItemT = TypeVar("ItemT")
HostT = TypeVar("HostT")
P = TypeVar("P", bound="PrimitiveSpec[Any, Any, Any, Any]")
DataOut = TypeVar("DataOut", covariant=True)
ItemOut = TypeVar("ItemOut", covariant=True)
PointT = TypeVar("PointT")


@dataclass(frozen=True)
class BinaryLayout:
    """Root-zero binary hierarchy with geometry packed in leaf order."""


@dataclass(frozen=True)
class IndexSpec(Generic[PrimitiveT]):
    """Static primitive and tree layout used to specialize a query."""

    primitive: PrimitiveT
    layout: BinaryLayout = BinaryLayout()

    @property
    def data_type(self: IndexSpec[DevicePrimitiveSpec[GeometryT, Any, Any]]) -> WarpType[GeometryT]:
        """The primitive's packed device data type."""
        return self.primitive.data_type

    @property
    def item_type(self: IndexSpec[DevicePrimitiveSpec[Any, ItemT, Any]]) -> WarpType[ItemT]:
        """The primitive's loaded device item type."""
        return self.primitive.item_type

    @property
    def space(self: IndexSpec[DevicePrimitiveSpec[Any, Any, PointT]]) -> SpaceSpec[PointT]:
        """The primitive's coordinate space."""
        return self.primitive.space

    def pack(self: IndexSpec[PrimitiveSpec[HostT, Any, Any, Any]], data: HostT,
             ids: np.ndarray | jax.Array) -> HostT:
        """Pack host source geometry in BVH slot order."""
        return self.primitive.pack(data, ids)

    def __post_init__(self):
        if type(self.layout) is not BinaryLayout:
            raise ValueError("BVH queries require BinaryLayout")


class DeviceIndexSpec(Protocol[PrimitiveT, DataOut, ItemOut, PointT]):
    """Typed view of an index that retains its primitive and device ABI."""

    @property
    def primitive(self) -> PrimitiveT: ...
    @property
    def layout(self) -> BinaryLayout: ...
    @property
    def data_type(self) -> WarpType[DataOut]: ...
    @property
    def item_type(self) -> WarpType[ItemOut]: ...
    @property
    def space(self) -> SpaceSpec[PointT]: ...


class HostIndexSpec(DeviceIndexSpec[PrimitiveT, DataOut, ItemOut, PointT],
                    Protocol[PrimitiveT, DataOut, ItemOut, PointT, HostT]):
    """Typed index view with host geometry packing."""

    def pack(self, data: HostT, ids: np.ndarray | jax.Array) -> HostT: ...


class IndexData(NamedTuple, Generic[GeometryT]):
    """Array pytree passed into a bound query, including under JAX transforms."""

    tree: TreeData
    geometry: GeometryT


@dataclass(frozen=True)
class Index(Generic[PrimitiveT, GeometryT]):
    spec: IndexSpec[PrimitiveT]
    data: IndexData[GeometryT]


def build(
    primitive: P,
    source: GeometryT,
    *,
    builder: Literal["sah", "lbvh"] = "sah",
    config: Config | None = None,
) -> Index[P, GeometryT]:
    """Build an index over a primitive's source geometry."""
    from sengi.bvh.device_tree import build_device_tree

    spec = IndexSpec(primitive)
    tree, geometry = build_device_tree(spec, source, config, builder=builder)
    return Index(spec, IndexData(tree, geometry))
