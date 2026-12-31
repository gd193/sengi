"""JAX FFI; vmap batches queries while sharing BVH arrays."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class QueryOrder:
    """A permutation of flattened query rows, produced by morton_order.

    indices maps execution rows to original rows. Keep the logical batch
    shape static so a stack of vmapped orders cannot act as one global sort.
    """

    indices: jax.Array
    batch_shape: tuple[int, ...] = field(metadata={"static": True})

    def gather(self, shape, args):
        if self.batch_shape != shape or self.indices.shape != (args[0].shape[0],):
            raise ValueError("order must match the query batch shape")
        if self.indices.dtype != jnp.int32:
            raise TypeError("order indices must be int32")
        return tuple(jnp.take(arg, self.indices, axis=0, mode="clip") for arg in args)

    def restore(self, outputs):
        return tuple(jnp.empty_like(out).at[self.indices].set(out, unique_indices=True)
                     for out in outputs)


def flatten_vector_queries(x: ArrayLike, dimension: int) -> tuple[jax.Array, tuple[int, ...]]:
    """Convert vectors of shape `(..., dimension)` to float32 rows and return the batch shape."""
    x = jnp.asarray(x, dtype=jnp.float32)
    if x.shape[-1:] != (dimension,):
        raise ValueError(f"expected query shape (..., {dimension}), got {x.shape}")
    batch_shape = x.shape[:-1]
    return x.reshape((-1, dimension)), batch_shape


@lru_cache(maxsize=None)
def batched_kernel(kernel, num_query_args, output_names, block_dim, output_shapes=None, check_batch=None):
    import warp as wp

    ffi_call = wp.jax_kernel(kernel, num_outputs=len(output_names),
                              vmap_method="expand_dims", block_dim=block_dim)

    @jax.custom_batching.custom_vmap
    def selective_call(*args):
        if check_batch is not None:
            check_batch(args[0].shape[0])
        dims = None
        if output_shapes is not None:
            dims = {name: (args[0].shape[0],) + shape for name, shape in
                    zip(output_names, output_shapes, strict=True)}
        return tuple(ffi_call(*args, output_dims=dims))

    @selective_call.def_vmap
    def selective_vmap(axis_size, in_batched, *args):
        query_args = args[:num_query_args]
        payload_args = args[num_query_args:]
        payload_batched = in_batched[num_query_args:]
        if any(payload_batched):
            raise ValueError("Warp BVH payload arrays must remain unbatched under vmap")

        query_count = query_args[0].shape[1 if in_batched[0] else 0]
        expanded = []
        for arg, is_batched in zip(query_args, in_batched[:num_query_args]):
            value = arg if is_batched else jnp.broadcast_to(arg, (axis_size,) + arg.shape)
            expanded.append(value.reshape((-1,) + value.shape[2:]))

        outputs = selective_call(*expanded, *payload_args)
        reshaped = tuple(out.reshape((axis_size, query_count) + out.shape[1:])
                         for out in outputs)
        return reshaped, (True,) * len(reshaped)

    return selective_call
