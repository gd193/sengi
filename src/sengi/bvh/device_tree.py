"""Primitive-independent BVH arrays."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp

from sengi.bvh import lbvh, sah
from sengi.bvh._native import library
from sengi.bvh.bounds import _embedded_bounds, _validated_bounds
from sengi.bvh.config import Config
from sengi.bvh.index import IndexSpec
from sengi.bvh.tree import (
    MAX_TREE_DEPTH,
    BVHPayload,
    _int32_array,
    _pack_nodes,
    _validated_topology,
)
from sengi.warp.arrays import validate_device_payload
from sengi.warp.contracts import struct_fields, warp_struct

STACK_CAPACITY = MAX_TREE_DEPTH
_PAYLOAD_BUILDERS = {"sah": sah.payload_builder, "lbvh": lbvh.payload_builder}


@warp_struct
class DeviceTree:
    node_lower: wp.array(dtype=wp.vec3)
    node_upper: wp.array(dtype=wp.vec3)
    node_left: wp.array(dtype=wp.int32)
    node_right: wp.array(dtype=wp.int32)
    node_leaf_offset: wp.array(dtype=wp.int32)
    node_leaf_count: wp.array(dtype=wp.int32)
    prim_ids: wp.array(dtype=wp.int32)
    packed_nodes: wp.array2d(dtype=wp.vec4)


def validate_packed_node_layout(packed_nodes: wp.array, node_count: int) -> None:
    """Check the packed node extents and vector-load alignment."""
    if packed_nodes.shape != (node_count, 2):
        raise ValueError(f"packed_nodes must have shape ({node_count}, 2)")
    if node_count and (not packed_nodes.ptr or packed_nodes.ptr % 16):
        raise ValueError("packed_nodes must have a 16-byte aligned base address")


def validate_device_tree(tree: DeviceTree, *, device: Any) -> None:
    """Check tree buffer storage, device, and extents before a caller launch."""
    validate_device_payload(tree, DeviceTree, device=device)
    node_count = _validate_node_arrays(tree, ())
    validate_packed_node_layout(tree.packed_nodes, node_count)


def _validate_node_arrays(tree, bound_components: tuple[int, ...]) -> int:
    lower_shape = tree.node_lower.shape
    if lower_shape[1:] != bound_components or len(lower_shape) != 1 + len(bound_components):
        raise ValueError(f"node_lower must have shape (node_count{', 3' if bound_components else ''})")
    node_count = lower_shape[0]
    if tree.node_upper.shape != lower_shape:
        raise ValueError(f"node_upper must have shape {lower_shape}")
    for name in ("node_left", "node_right", "node_leaf_offset", "node_leaf_count"):
        if getattr(tree, name).shape != (node_count,):
            raise ValueError(f"{name} must have shape ({node_count},)")
    if len(tree.prim_ids.shape) != 1:
        raise ValueError("prim_ids must have shape (primitive_count,)")
    return node_count


@dataclass(frozen=True)
class IndexSchema:
    """Static primitive and host geometry schema."""

    spec: IndexSpec[Any]
    geometry_type: type


@partial(jax.tree_util.register_dataclass,
         data_fields=tuple(struct_fields(DeviceTree)), meta_fields=("schema",))
@dataclass(frozen=True, eq=False)
class TreeData:
    """Packed BVH arrays with a static schema for the leaf-ordered geometry."""

    node_lower: jax.Array
    node_upper: jax.Array
    node_left: jax.Array
    node_right: jax.Array
    node_leaf_offset: jax.Array
    node_leaf_count: jax.Array
    prim_ids: jax.Array
    packed_nodes: jax.Array
    schema: IndexSchema

    def validate_array_layout(self) -> None:
        """Check static extents of the JAX representation before dispatch."""
        node_count = _validate_node_arrays(self, (3,))
        if self.packed_nodes.shape != (node_count, 2, 4):
            raise ValueError(f"packed_nodes must have shape ({node_count}, 2, 4)")

    def validate_geometry(self, geometry: object, primitive: object) -> None:
        """Reject geometry incompatible with a query's static specialization."""
        schema = self.schema
        if schema.spec.primitive != primitive or type(geometry) is not schema.geometry_type:
            raise TypeError("index data is incompatible with the bound primitive or geometry schema")


def build_device_tree(spec, data, config=None, *, builder="sah"):
    """Build a binary SAH or Morton LBVH and pack geometry in leaf order."""
    primitive = spec.primitive
    space = primitive.space
    if builder not in _PAYLOAD_BUILDERS:
        raise ValueError("builder must be 'sah' or 'lbvh'")
    build = _PAYLOAD_BUILDERS[builder](space)
    config = Config() if config is None else config
    lo, hi = _validated_bounds(*primitive.bounds(data), dimension=space.dimension)
    if not len(lo):
        empty = jnp.empty((0,), jnp.int32)
        bounds = jnp.empty((0, 3), jnp.float32)
        packed = jnp.empty((0, 2, 4), jnp.float32)
        geometry = spec.pack(data, empty)
        tree = TreeData(bounds, bounds, empty, empty, empty, empty, empty, packed,
                        IndexSchema(spec, type(geometry)))
        return tree, geometry
    if len(lo) >= 2**31:
        raise ValueError("primitive IDs must fit int32")
    lo, hi = _embedded_bounds(space, lo, hi)
    built = build(lo, hi, min(config.leaf_size_threshold, len(lo)))
    return pack_built_tree(spec, data, built, lo, hi)


def pack_built_tree(spec, data, built: BVHPayload, lo: np.ndarray, hi: np.ndarray):
    """Validate and pack a builder payload using the source's validated (N, 3) bounds."""
    arrays, _ = _validated_topology(built, len(lo))

    ids = _int32_array("prim_ids", built.prim_ids)
    if ids.shape != (len(lo),):
        raise ValueError("tree primitive IDs must be a permutation of the input IDs")
    node_lo, node_hi = (np.require(a, requirements=["C", "A"])
                        for a in (built.node_lower, built.node_upper))
    count = arrays["node_leaf_count"]
    offset = arrays["node_leaf_offset"]
    left, right = arrays["node_left"], arrays["node_right"]
    if (node_lo.shape != (len(count), 3) or node_hi.shape != node_lo.shape
            or node_lo.dtype != np.float32 or node_hi.dtype != np.float32):
        raise ValueError("tree bounds must be finite, ordered float32 arrays of shape (nodes, 3)")
    if (lo.shape != (len(ids), 3) or hi.shape != lo.shape
            or lo.dtype != np.float32 or hi.dtype != np.float32):
        raise ValueError("primitive bounds must be float32 arrays of shape (N, 3)")
    library().validate_bounds(
        len(count), len(ids), left, right, offset, count, ids, node_lo, node_hi,
        np.require(lo, requirements=["C", "A"]), np.require(hi, requirements=["C", "A"]),
    )
    internal = count == 0

    # Each packed node is 32 bytes. Keep root zero and put siblings at
    # (2, 3), (4, 5), ... . In an odd-sized tree the last pair wraps to
    # slot one, avoiding a padding node. Retain the builder's left-child
    # order across pairs so consecutively allocated SAH subtrees stay local.
    if len(count) > 1:
        parents = np.flatnonzero(internal)
        parents = parents[np.argsort(left[parents], kind="stable")]
        order = np.empty(len(count), dtype=np.int32)
        order[0] = 0
        order[2::2] = left[parents]
        order[3::2] = right[parents[:-1]]
        order[1] = right[parents[-1]]
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order), dtype=np.int32)
        left, right = left[order], right[order]
        branches = internal[order]
        left[branches] = rank[left[branches]]
        right[branches] = rank[right[branches]]
        node_lo, node_hi = node_lo[order], node_hi[order]
        offset, count = offset[order], count[order]

    return pack_device_tree(spec, data, node_lo, node_hi, left, right, offset, count, ids)


def pack_device_tree(spec, data, node_lower, node_upper, node_left, node_right,
                     node_leaf_offset, node_leaf_count, prim_ids):
    """Upload a validated tree and pack its source geometry in leaf order."""
    packed = _pack_nodes(node_lower, node_upper, node_left, node_right,
                             node_leaf_offset, node_leaf_count)
    device_ids = jnp.asarray(prim_ids)
    geometry = spec.pack(data, device_ids)
    tree = TreeData(*(jnp.asarray(a) for a in (node_lower, node_upper, node_left, node_right,
                                               node_leaf_offset, node_leaf_count, device_ids, packed)),
                    schema=IndexSchema(spec, type(geometry)))
    return tree, geometry
