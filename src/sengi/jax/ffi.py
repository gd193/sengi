"""JAX FFI; vmap batches queries while sharing BVH arrays."""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


def flatten_vector_queries(x: ArrayLike, dimension: int) -> tuple[jax.Array, tuple[int, ...]]:
    """Convert vectors of shape `(..., dimension)` to float32 rows and return the batch shape."""
    x = jnp.asarray(x, dtype=jnp.float32)
    if x.shape[-1:] != (dimension,):
        raise ValueError(f"expected query shape (..., {dimension}), got {x.shape}")
    batch_shape = x.shape[:-1]
    return x.reshape((-1, dimension)), batch_shape


@lru_cache(maxsize=None)
def batched_kernel(kernel, num_query_args, num_outputs, block_dim, output_shapes=None, check_batch=None):
    import warp as wp

    ffi_call = wp.jax_kernel(kernel, num_outputs=num_outputs,
                              vmap_method="expand_dims", block_dim=block_dim)

    @jax.custom_batching.custom_vmap
    def selective_call(*args):
        if check_batch is not None:
            check_batch(args[0].shape[0])
        dims = None
        if output_shapes is not None:
            dims = {arg.label: (args[0].shape[0],) + shape for arg, shape in
                    zip(kernel.adj.args[-num_outputs:], output_shapes, strict=True)}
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
