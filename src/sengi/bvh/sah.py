"""Stable eight-bin object SAH for raw bounds and primitive-generic indexes."""
from functools import partial

import jax.numpy as jnp
from jax.typing import ArrayLike

from sengi.bvh import _native
from sengi.bvh.bounds import _validated_bounds
from sengi.bvh.config import Config
from sengi.bvh.tree import MAX_TREE_DEPTH, BVHPayload, _check_depth

NATIVE_SOURCES = _native.SOURCES
# Values correspond to bvh::SahMeasure in geometry/native/sah_measure.h.
_MEASURES = {"surface_area": 0, "perimeter": 1}


def _build_payload(lo, hi, leaf_size, *, measure: int) -> BVHPayload:
    # Keep host arrays through validation and packing. Only upload the final layout.
    try:
        return BVHPayload(*_native.build_arrays(lo, hi, leaf_size, MAX_TREE_DEPTH, measure))
    except _native.DepthExceeded:
        _check_depth(MAX_TREE_DEPTH + 1, "sah")
        raise


def payload_builder(space):
    """Bind the host measure declared by the space."""
    measure = space.sah_measure
    if measure not in _MEASURES:
        raise TypeError("space.sah_measure must be 'perimeter' or 'surface_area'")
    return partial(_build_payload, measure=_MEASURES[measure])


def build(lower: ArrayLike, upper: ArrayLike, config: Config | None = None) -> BVHPayload:
    """Build a JAX SAH payload from primitive bounds with shape (N, 3)."""
    config = config if config is not None else Config()
    lo, hi = _validated_bounds(lower, upper)
    payload = _build_payload(lo, hi, config.leaf_size_threshold, measure=_MEASURES["surface_area"])
    return BVHPayload(*map(jnp.asarray, payload))
