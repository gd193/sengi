"""Prepare boundary metadata for the source geometry of a packed index."""
from __future__ import annotations

from typing import Any, Callable, TypeVar, cast, overload

import jax
import numpy as np

from sengi.boundary.data import BoundaryAdapter, BoundaryData, BoundaryPrimitive, resolve_boundary_adapter
from sengi.bvh.index import Index
from sengi.warp.contracts import PrimitiveSpec


GeometryT = TypeVar("GeometryT")
DeviceT = TypeVar("DeviceT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
CoreHostT = TypeVar("CoreHostT")
CoreDeviceT = TypeVar("CoreDeviceT")
FeatureHostT = TypeVar("FeatureHostT")
FeatureDeviceT = TypeVar("FeatureDeviceT")
FeatureItemT = TypeVar("FeatureItemT")


def _validate_source(index: Index[PrimitiveSpec[Any, Any, Any, Any], Any], source: Any) -> None:
    """Check that source geometry and connectivity reproduce the packed index."""
    primitive = index.spec.primitive
    tree, geometry = index.data
    tree.validate_geometry(geometry, primitive)
    # JAX exposes the tree definition through its extension module.
    flatten = cast(Callable[[Any], tuple[list[Any], object]],
                   jax.tree_util.tree_flatten)  # pyright: ignore[reportUnknownMemberType]
    expected_leaves, expected_schema = flatten(geometry)
    try:
        source_lower, source_upper = primitive.bounds(source)
        if len(source_lower) != len(tree.prim_ids) or len(source_upper) != len(tree.prim_ids):
            raise ValueError("source primitive count differs")
        packed = primitive.pack(source, tree.prim_ids)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("source geometry does not match the packed index") from exc
    leaves, schema = flatten(packed)
    if schema != expected_schema or any(
        actual is not expected and not np.array_equal(actual, expected)
        for actual, expected in zip(leaves, expected_leaves, strict=True)
    ):
        raise ValueError("source geometry does not match the packed index")


@overload
def prepare_boundary(
    index: Index[PrimitiveSpec[GeometryT, DeviceT, ItemT, PointT], GeometryT],
    source: GeometryT,
    *,
    adapter: BoundaryAdapter[GeometryT, DeviceT, ItemT, PointT,
                             CoreHostT, CoreDeviceT, FeatureHostT, FeatureDeviceT, FeatureItemT],
    silhouettes: bool = True,
) -> BoundaryData[GeometryT, CoreHostT, FeatureHostT]: ...


@overload
def prepare_boundary(
    index: Index[BoundaryPrimitive[GeometryT, DeviceT, ItemT, PointT,
                                 CoreHostT, CoreDeviceT, FeatureHostT, FeatureDeviceT, FeatureItemT], GeometryT],
    source: GeometryT,
    *,
    adapter: None = None,
    silhouettes: bool = True,
) -> BoundaryData[GeometryT, CoreHostT, FeatureHostT]: ...


def prepare_boundary(
    index: Index[PrimitiveSpec[Any, Any, Any, Any], Any],
    source: Any,
    *,
    adapter: BoundaryAdapter[Any, Any, Any, Any, Any, Any, Any, Any, Any] | None = None,
    silhouettes: bool = True,
) -> BoundaryData[Any, Any, Any]:
    """Prepare metadata for a BVH using the same source used to build it."""
    _validate_source(index, source)
    primitive = index.spec.primitive
    tree, geometry = index.data
    boundary_primitive = cast(BoundaryPrimitive[Any, Any, Any, Any, Any, Any, Any, Any, Any], primitive)
    resolved = (resolve_boundary_adapter(boundary_primitive) if adapter is None
                else resolve_boundary_adapter(primitive, adapter))
    core = resolved.prepare(primitive, source)
    meta = None
    if silhouettes:
        if resolved.build_silhouette is None or resolved.feature_primitive is None:
            raise TypeError("boundary adapter has no silhouette construction")
        meta = resolved.build_silhouette(core, tree, geometry)
    core = resolved.pack_core(core, source, tree, geometry)
    return BoundaryData(index.data, core, meta)
