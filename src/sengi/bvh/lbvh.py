"""Host-side Karras LBVH construction.

Warp computes and sorts Morton keys on the build device. NumPy constructs
and refits the radix tree. The builder returns the shared JAX-array payload.

Fixed-size Morton leaves can increase ray traversal work. On the 1.31M-triangle
Bunny at leaf threshold 16, first-hit rays tested 48 triangles per ray on
average with LBVH versus 7.5 with SAH, though LBVH built faster.
"""
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import jax.numpy as jnp
from jax.typing import ArrayLike

from sengi.bvh.config import Config
from sengi.bvh.tree import BVHPayload, _check_depth
from sengi.bvh.bounds import _validated_bounds

if TYPE_CHECKING:
    from sengi.warp.contracts import SpaceSpec


# =====================================================================
# Count leading zeros for radix tree prefix comparisons.
# =====================================================================


def _clz_u64_np(x: np.ndarray) -> np.ndarray:
    """Branchless CLZ for uint64 NumPy arrays.

    Mirrors yggdrax/_tree_impl.py:90-128 but vectorised in NumPy.
    """
    x = x.astype(np.uint64).copy()
    n = np.zeros_like(x, dtype=np.int32)
    # (test_shift, update_shift, add) — update_shift halves each step so
    # the surviving low bits move into the next test window. Mirrors
    # yggdrax/_tree_impl_build.py:99-127 (`_clz_u64`).
    for test_shift, upd_shift, add in (
        (np.uint64(32), np.uint64(32), 32),
        (np.uint64(48), np.uint64(16), 16),
        (np.uint64(56), np.uint64(8), 8),
        (np.uint64(60), np.uint64(4), 4),
        (np.uint64(62), np.uint64(2), 2),
        (np.uint64(63), np.uint64(1), 1),
    ):
        y = x >> test_shift
        zero = (y == 0)
        n = n + np.where(zero, add, 0).astype(np.int32)
        x = np.where(zero, x << upd_shift, x)
    return np.where(x == 0, np.int32(64), n)


# =====================================================================
# Karras-2012 internal-node solve (build steps 4-9), NumPy edition.
# Source: yggdrax/_tree_impl.py:191-303 (`_build_tree_from_leaf_partitions`).
# =====================================================================


def _karras_internal_solve_np(leaf_codes: np.ndarray, num_leaves: int):
    """Solve the left and right child IDs of every internal node."""
    num_internal = num_leaves - 1
    indices = np.arange(num_internal, dtype=np.int32)

    def _delta_vec(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        cond = (j >= 0) & (j < num_leaves)
        safe_j = np.where(cond, j, 0)
        ci = leaf_codes[i]
        cj = leaf_codes[safe_j]
        same = ci == cj
        clz_code = _clz_u64_np(np.bitwise_xor(ci, cj))
        clz_idx = _clz_u64_np(np.bitwise_xor(
            i.astype(np.uint64), safe_j.astype(np.uint64)))
        val = np.where(same, np.int32(64) + clz_idx, clz_code)
        return np.where(cond, val, np.int32(-1))

    delta_plus = _delta_vec(indices, indices + 1)
    delta_minus = _delta_vec(indices, indices - 1)
    d = np.sign(delta_plus - delta_minus).astype(np.int32)
    d = np.where(indices == 0, np.int32(1), d)
    d = np.where(d == 0, np.int32(1), d)

    delta_min = _delta_vec(indices, indices - d)

    # Note step build:6 — exponential-search range upper bound (31 steps).
    span = np.zeros_like(indices)
    for k in range(30, -1, -1):
        step = np.int32(1 << k)
        candidate = indices + (span + step) * d
        delta_candidate = _delta_vec(indices, candidate)
        cond = ((candidate >= 0) & (candidate < num_leaves)
                & (delta_candidate > delta_min))
        span = np.where(cond, span + step, span)

    end_idx = indices + span * d
    first = np.minimum(indices, end_idx)
    last = np.maximum(indices, end_idx)

    # Use the same leaf-index suffix for the split as for the range.
    # Morton codes can coincide even for spatially distinct primitives.
    common_prefix = _delta_vec(first, last)

    # Note step build:8 — binary-search the split (31 steps).
    split = first.copy()
    for k in range(30, -1, -1):
        step = np.int32(1 << k)
        mid = split + step
        safe_mid = np.where(mid < last, mid, last)
        cmp = _delta_vec(first, safe_mid)
        cond = (mid < last) & (cmp > common_prefix)
        split = np.where(cond, mid, split)

    left_is_leaf = (split == first)
    right_is_leaf = (split + 1 == last)

    leaf_offset = np.int32(num_internal)
    left_child = np.where(left_is_leaf, leaf_offset + first, split).astype(np.int32)
    right_child = np.where(right_is_leaf, leaf_offset + last, split + 1).astype(np.int32)

    return left_child, right_child


# =====================================================================
# AABB refit (host-side NumPy bottom-up walk).
# Equivalent to cuBQL's `refit.h` rendezvous refit.
# =====================================================================


def _refit_aabbs_np(node_left: np.ndarray, node_right: np.ndarray,
                    node_leaf_offset: np.ndarray, node_leaf_count: np.ndarray,
                    prim_ids: np.ndarray,
                    prim_lo: np.ndarray, prim_hi: np.ndarray,
                    num_internal: int, num_leaves: int):
    total = num_internal + num_leaves
    INF = np.float32(np.inf)
    node_lo = np.full((total, 3), INF, dtype=np.float32)
    node_hi = np.full((total, 3), -INF, dtype=np.float32)

    # Initialise leaf bounds.
    for li in range(num_leaves):
        node_id = num_internal + li
        start = int(node_leaf_offset[node_id])
        count = int(node_leaf_count[node_id])
        if count <= 0:
            continue
        ids = prim_ids[start:start + count]
        node_lo[node_id] = prim_lo[ids].min(axis=0)
        node_hi[node_id] = prim_hi[ids].max(axis=0)

    if num_internal == 0:
        return node_lo, node_hi

    # Refit a parent once both children have settled.
    parent = np.full((total,), -1, dtype=np.int32)
    parent[node_left[:num_internal]] = np.arange(num_internal, dtype=np.int32)
    parent[node_right[:num_internal]] = np.arange(num_internal, dtype=np.int32)

    ready = np.zeros((num_internal,), dtype=np.int32)
    # A parent becomes ready one round after its taller child. The root's
    # round is therefore the maximum leaf depth, even for unbalanced trees.
    level = range(num_internal, total)
    height = 0
    while level:
        _check_depth(height, "lbvh")
        parents = []
        for node in level:
            p = parent[node]
            if p < 0:
                continue
            ready[p] += 1
            if ready[p] == 2:
                l = int(node_left[p])
                r = int(node_right[p])
                node_lo[p] = np.minimum(node_lo[l], node_lo[r])
                node_hi[p] = np.maximum(node_hi[l], node_hi[r])
                parents.append(p)
        level = parents
        height += 1

    return node_lo, node_hi


# =====================================================================
# Build entry point.
# =====================================================================


def _build_payload(space, prim_lo_np: np.ndarray, prim_hi_np: np.ndarray,
                   leaf_size: int) -> BVHPayload:
    """Build the shared payload from primitive bounds embedded in 3D."""
    n = len(prim_lo_np)
    if n == 0:
        raise ValueError("tree builders require at least one primitive")

    import jax
    import warp as wp

    from sengi.warp.sort import morton_keys_device, sort_permutation_device

    device = wp.device_from_jax(jax.config.jax_default_device or jax.devices()[0])
    lower = space.project_points_np(prim_lo_np)
    upper = space.project_points_np(prim_hi_np)
    centroids = lower + upper
    centroids *= np.float32(0.5)
    points = wp.array(centroids, dtype=space.point_type, device=device)
    keys = morton_keys_device(space, points)
    sorted_indices = sort_permutation_device(keys, end_bit=space.morton_bits).numpy()

    # Note step build:3 — partition sorted stream into Morton leaves.
    leaf_starts = np.arange(0, n, leaf_size, dtype=np.int32)
    leaf_ends = np.minimum(leaf_starts.astype(np.int64) + leaf_size, n).astype(np.int32)
    num_leaves = int(leaf_starts.shape[0])
    num_internal = num_leaves - 1
    total = num_internal + num_leaves

    node_left = np.full((total,), -1, dtype=np.int32)
    node_right = np.full((total,), -1, dtype=np.int32)
    node_leaf_offset = np.zeros((total,), dtype=np.int32)
    node_leaf_count = np.zeros((total,), dtype=np.int32)
    node_leaf_offset[num_internal:] = leaf_starts
    node_leaf_count[num_internal:] = leaf_ends - leaf_starts

    if num_internal > 0:
        leaf_codes = keys.numpy()[sorted_indices[leaf_starts]]
        lc, rc = _karras_internal_solve_np(leaf_codes, num_leaves)
        node_left[:num_internal] = lc
        node_right[:num_internal] = rc
        # Internal nodes have leaf_count = 0 (already zero-initialised).

    # Refit.
    node_lo, node_hi = _refit_aabbs_np(
        node_left, node_right, node_leaf_offset, node_leaf_count,
        sorted_indices, prim_lo_np, prim_hi_np,
        num_internal=num_internal, num_leaves=num_leaves,
    )

    return BVHPayload(
        node_lower=jnp.asarray(node_lo),
        node_upper=jnp.asarray(node_hi),
        node_left=jnp.asarray(node_left),
        node_right=jnp.asarray(node_right),
        node_leaf_offset=jnp.asarray(node_leaf_offset),
        node_leaf_count=jnp.asarray(node_leaf_count),
        prim_ids=jnp.asarray(sorted_indices),
        root=jnp.asarray(np.int32(0)),
    )


def payload_builder(space: SpaceSpec[Any]):
    """Bind the Morton encoder for a builder receiving embedded bounds."""
    return partial(_build_payload, space)


def build(lower: ArrayLike, upper: ArrayLike, config: Config | None = None, *,
          space: SpaceSpec[Any]) -> BVHPayload:
    """Build an LBVH payload from bounds in the given coordinate space."""
    config = config if config is not None else Config()
    lo, hi = _validated_bounds(lower, upper, dimension=space.dimension)
    return payload_builder(space)(space.embed_points_np(lo), space.embed_points_np(hi),
                                  config.leaf_size_threshold)
