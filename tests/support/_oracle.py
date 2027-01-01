"""Independent geometry and score oracles for the query tests."""
from __future__ import annotations

import numpy as np
import trimesh


def oracle_aabb_overlap(tm: trimesh.Trimesh,
                        q_los: np.ndarray, q_his: np.ndarray) -> np.ndarray:
    """Per-query bool: does any face's AABB overlap `[q_lo, q_hi]`?

    Uses trimesh's per-face vertex extraction, then a simple SoA AABB
    check independent of the primitive specification’s bounds implementation.
    """
    v = np.asarray(tm.vertices, dtype=np.float32)
    f = np.asarray(tm.faces, dtype=np.int32)
    tri_v = v[f]                                     # (F, 3, 3)
    f_lo = tri_v.min(axis=1)                         # (F, 3)
    f_hi = tri_v.max(axis=1)                         # (F, 3)

    # (M, F) overlap matrix via broadcasting.
    overlaps = ((f_lo[None, :, :] <= q_his[:, None, :]).all(axis=-1) &
                (q_los[:, None, :] <= f_hi[None, :, :]).all(axis=-1))
    return overlaps.any(axis=1)


def knn_reference(scores, k, cap=np.inf):
    """Brute-force scores and one admissible set of primitive IDs."""
    scores = np.asarray(scores)
    shape = scores.shape[:-1]
    caps = np.broadcast_to(cap, shape)
    values = np.full(shape+(k,), np.inf, np.float32)
    ids = np.full(shape+(k,), -1, np.int32)
    count = np.zeros(shape, np.int32)
    for row in np.ndindex(shape):
        selected = np.argsort(scores[row])
        selected = selected[scores[row][selected] <= caps[row]][:k]
        count[row] = len(selected)
        values[row][:len(selected)] = scores[row][selected]
        ids[row][:len(selected)] = selected
    return values, ids, count, (count > 0).astype(np.int32)


def assert_knn_ids(scores, ids, expected_values):
    """Each reported ID must be distinct in its row and realize the expected score."""
    scores, ids = np.asarray(scores), np.asarray(ids)
    valid = np.isfinite(expected_values)
    np.testing.assert_array_equal(ids[~valid], -1)
    assert np.all((ids[valid] >= 0) & (ids[valid] < scores.shape[-1]))
    selected = np.take_along_axis(scores, np.maximum(ids, 0), axis=-1)
    np.testing.assert_array_equal(selected[valid], expected_values[valid])
    for row, mask in zip(ids.reshape(-1, ids.shape[-1]), valid.reshape(-1, ids.shape[-1])):
        assert np.unique(row[mask]).size == mask.sum()
