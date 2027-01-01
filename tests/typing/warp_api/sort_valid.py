import jax
import warp as wp

from sengi.geometry.space import Space2, Space3
from sengi.warp.sort import (
    morton_keys, morton_keys_device, morton_order_device, point_bounds, point_bounds_device,
    sort_permutation, sort_permutation_device,
)


def order_jax(points: jax.Array) -> jax.Array:
    space = Space2()
    lower, upper = point_bounds(space, points)
    return sort_permutation(morton_keys(space, points, lower, upper), end_bit=space.morton_bits)


def order_warp(points: wp.array[wp.vec3, int]) -> wp.array[wp.int32, int]:
    return morton_order_device(Space3(), points)


def order_in_box(points: wp.array[wp.vec3, int]) -> wp.array[wp.int32, int]:
    space = Space3()
    lower, upper = point_bounds_device(space, points)
    return sort_permutation_device(
        morton_keys_device(space, points, lower, upper), end_bit=space.morton_bits,
    )
