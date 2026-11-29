"""Static query specialization and dynamic data for a binary BVH."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, TypeVar, cast

from .config import Config

if TYPE_CHECKING:
    from sengi.bvh.device_tree import TreeData
    from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec

PrimitiveT = TypeVar("PrimitiveT", bound="DevicePrimitiveSpec[Any, Any, Any]", covariant=True)
GeometryT = TypeVar("GeometryT")
P = TypeVar("P", bound="PrimitiveSpec[Any, Any, Any, Any]")


@dataclass(frozen=True)
class BinaryLayout:
    """Root-zero binary hierarchy with geometry packed in leaf order."""


@dataclass(frozen=True)
class IndexSpec(Generic[PrimitiveT]):
    """Static primitive and tree layout used to specialize a query."""

    primitive: PrimitiveT
    layout: BinaryLayout = BinaryLayout()

    def __post_init__(self):
        if type(self.layout) is not BinaryLayout:
            raise ValueError("BVH queries require BinaryLayout")


class IndexData(NamedTuple, Generic[GeometryT]):
    """Array pytree passed into a bound query, including under JAX transforms."""

    tree: TreeData
    geometry: GeometryT

    @property
    def spec(self) -> IndexSpec[Any]:
        """Static specialization for this packed index data."""
        return self.tree._schema.spec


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

    tree, geometry = build_device_tree(primitive, source, config, builder=builder)
    data = IndexData(tree, geometry)
    return Index(cast(IndexSpec[P], data.spec), data)
