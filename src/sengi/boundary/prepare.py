"""Prepare boundary metadata for the source geometry of a packed index."""
from __future__ import annotations

from typing import Any, Callable, Literal, TypeVar, cast, overload

import jax
import numpy as np

from sengi.boundary.data import (
    BOUNDARY_PREPARATION, SILHOUETTE_FEATURES, BoundaryData, BoundaryPreparationOps,
    BoundaryPreparationPrimitive, PreparedFeaturePrimitive, SilhouetteFeatureOps, SilhouetteFeaturePrimitive,
)
from sengi.bvh.index import Index
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, resolve_capability


H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")
CH = TypeVar("CH")
FH = TypeVar("FH")
FD = TypeVar("FD")
FI = TypeVar("FI")
FP = TypeVar("FP", bound=DevicePrimitiveSpec[Any, Any, Any])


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
def prepare_boundary(index: Index[PreparedFeaturePrimitive[H, D, I, P, CH, FH, FD, FI, FP], H], source: H, *,
                     preparation: None = None, features: None = None,
                     silhouettes: Literal[True] = True) -> BoundaryData[H, CH, FH]: ...


@overload
def prepare_boundary(index: Index[BoundaryPreparationPrimitive[H, D, I, P, CH], H], source: H, *,
                     preparation: None = None, features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, FP],
                     silhouettes: Literal[True] = True) -> BoundaryData[H, CH, FH]: ...


@overload
def prepare_boundary(index: Index[SilhouetteFeaturePrimitive[H, D, I, P, CH, FH, FD, FI, FP], H], source: H, *,
                     preparation: BoundaryPreparationOps[H, CH], features: None = None,
                     silhouettes: Literal[True] = True) -> BoundaryData[H, CH, FH]: ...


@overload
def prepare_boundary(index: Index[PrimitiveSpec[H, D, I, P], H], source: H, *,
                     preparation: BoundaryPreparationOps[H, CH], features: SilhouetteFeatureOps[H, CH, FH, FD, FI, P, FP],
                     silhouettes: Literal[True] = True) -> BoundaryData[H, CH, FH]: ...


@overload
def prepare_boundary(index: Index[BoundaryPreparationPrimitive[H, D, I, P, CH], H], source: H, *,
                     preparation: None = None, features: None = None,
                     silhouettes: Literal[False]) -> BoundaryData[H, CH, None]: ...


@overload
def prepare_boundary(index: Index[PrimitiveSpec[H, D, I, P], H], source: H, *,
                     preparation: BoundaryPreparationOps[H, CH], features: None = None,
                     silhouettes: Literal[False]) -> BoundaryData[H, CH, None]: ...


def prepare_boundary(
    index: Index[PrimitiveSpec[Any, Any, Any, Any], Any], source: Any, *,
    preparation: BoundaryPreparationOps[Any, Any] | None = None,
    features: SilhouetteFeatureOps[Any, Any, Any, Any, Any, Any, Any] | None = None,
    silhouettes: bool = True,
) -> BoundaryData[Any, Any, Any]:
    """Build features from source-order core and leaf-order geometry, then pack the core."""
    if not silhouettes and features is not None:
        raise TypeError("features requires silhouettes=True")
    primitive = index.spec.primitive
    preparation = resolve_capability(primitive, BOUNDARY_PREPARATION, preparation)
    feature_ops = resolve_capability(primitive, SILHOUETTE_FEATURES, features) if silhouettes else None
    _validate_source(index, source)
    tree, packed_geometry = index.data
    core = preparation.prepare(source)
    meta = feature_ops.build(core, tree, packed_geometry) if feature_ops is not None else None
    core = preparation.pack_core(core, source, tree, packed_geometry)
    return BoundaryData(index.data, core, meta)
