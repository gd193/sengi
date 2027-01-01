import jax
import warp as wp

from sengi.geometry.space import Space2
from sengi.warp.sort import (
    morton_keys, morton_keys_device, morton_order_device, sort_permutation, sort_permutation_device,
)


def wrong_array_interfaces(jax_keys: jax.Array, warp_keys: wp.array[wp.uint64, int],
                           points: wp.array[wp.vec3, int]) -> None:
    morton_keys(Space2(), warp_keys)  # expect: reportArgumentType
    sort_permutation(warp_keys)  # expect: reportArgumentType
    sort_permutation_device(jax_keys)  # expect: reportArgumentType
    morton_keys_device(Space2(), points)  # expect: reportArgumentType
    morton_order_device(Space2(), points)  # expect: reportArgumentType
