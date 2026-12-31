"""BVH payload — flat SoA arrays describing a binary AABB tree.

The host builders return this JAX-array pytree. Warp construction packs
it into its query payload with sibling pairs grouped together and primitive slots
in the builder's leaf order.

Layout (N_nodes total, N_leaves <= N_nodes, N_prim_refs >= n_primitives):
  node_lower:        (N_nodes, 3)   per-node AABB lower bound
  node_upper:        (N_nodes, 3)   per-node AABB upper bound
  node_left:         (N_nodes,)     left child index, -1 if leaf
  node_right:        (N_nodes,)     right child index, -1 if leaf
  node_leaf_offset:  (N_nodes,)     start in `prim_ids`, valid if leaf
  node_leaf_count:   (N_nodes,)     count in `prim_ids`, 0 if internal
  prim_ids:          (N_prim_refs,) primitive indices in leaf order
  root:              ()             root node index (typically 0)

Warp query construction stores packed tree and geometry in `IndexData`.
"""
from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from ._native import library

if TYPE_CHECKING:
    from sengi.bvh.device_tree import TreeData


# Depth counts edges from the root. Binary traversal can defer one sibling per edge.
MAX_TREE_DEPTH = 64


def _check_depth(depth: int, builder: str) -> None:
    if depth > MAX_TREE_DEPTH:
        raise ValueError(
            f"{builder.upper()} reached depth {depth}; binary BVHs support at most "
            f"{MAX_TREE_DEPTH}. Try a larger leaf_size_threshold or a different builder."
        )


class BVHPayload(NamedTuple):
    node_lower: jnp.ndarray
    node_upper: jnp.ndarray
    node_left: jnp.ndarray
    node_right: jnp.ndarray
    node_leaf_offset: jnp.ndarray
    node_leaf_count: jnp.ndarray
    prim_ids: jnp.ndarray
    root: jnp.ndarray


_PACKED_PAYLOAD_LIMIT = 1 << 31


def _int32_array(name, value):
    raw = np.asarray(value)
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"tree {name} must contain integers")
    if raw.size and (np.any(raw < np.iinfo(np.int32).min)
                     or np.any(raw > np.iinfo(np.int32).max)):
        raise ValueError(f"tree {name} exceeds int32 indexing")
    return np.require(raw, dtype=np.int32, requirements=["C", "A"])


def validate_tree(
    tree: BVHPayload | TreeData, n_refs: int,
) -> tuple[dict[str, NDArray[np.int32]], list[int]]:
    """Validate root-zero topology and leaf ranges and return int32 arrays and node postorder."""
    arrays, postorder = _validated_topology(tree, n_refs)
    return arrays, postorder.tolist()


def _validated_topology(tree, n_refs):
    arrays = {
        "node_left": _int32_array("node_left", tree.node_left),
        "node_right": _int32_array("node_right", tree.node_right),
        "node_leaf_offset": _int32_array("node_leaf_offset", tree.node_leaf_offset),
        "node_leaf_count": _int32_array("node_leaf_count", tree.node_leaf_count),
    }
    n_nodes = arrays["node_left"].shape[0] if arrays["node_left"].ndim == 1 else -1
    if n_nodes < 1 or any(value.shape != (n_nodes,) for value in arrays.values()):
        raise ValueError("tree index and leaf arrays must have matching shape (N,)")
    # Packed TreeData encodes root zero implicitly.
    if isinstance(tree, BVHPayload):
        root = _int32_array("root", tree.root)
        if root.size != 1 or int(root.reshape(())) != 0:
            raise ValueError("Warp BVH tree root must be node 0")
    if n_nodes >= _PACKED_PAYLOAD_LIMIT:
        raise ValueError("Warp BVH node indices exceed the 31-bit packed payload")

    n_refs = index(n_refs)
    if not 0 <= n_refs < _PACKED_PAYLOAD_LIMIT:
        raise ValueError("tree primitive references exceed the 31-bit packed payload")
    postorder = np.empty(n_nodes, dtype=np.int32)
    library().validate_tree(
        n_nodes, n_refs, arrays["node_left"], arrays["node_right"],
        arrays["node_leaf_offset"], arrays["node_leaf_count"], postorder,
    )
    return arrays, postorder


def _pack_nodes(node_lower, node_upper, left, right, offset, count):
    """float4 xyz=bounds; w holds uint32 bits, never numeric floats.
    Bit 31 marks leaves; low bits hold left/begin or right/end (exclusive)."""
    end = offset.astype(np.int64) + count.astype(np.int64)
    nodes = np.empty((len(left), 2, 4), dtype=np.float32)
    lower, upper = nodes[:, 0], nodes[:, 1]
    lower[:, :3] = node_lower
    upper[:, :3] = node_upper
    lower_bits = left.astype(np.uint32, copy=True)
    upper_bits = right.astype(np.uint32, copy=True)
    leaves = count > 0
    lower_bits[leaves] = offset[leaves].astype(np.uint32) | np.uint32(0x80000000)
    upper_bits[leaves] = end[leaves].astype(np.uint32) | np.uint32(0x80000000)
    lower[:, 3] = lower_bits.view(np.float32)
    upper[:, 3] = upper_bits.view(np.float32)
    return nodes
