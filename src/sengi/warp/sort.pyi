from typing import Any, TypeVar

import jax
import warp as wp

from sengi.warp.contracts import SpaceSpec

PointT = TypeVar("PointT")

def point_bounds_device(space: SpaceSpec[PointT], points: wp.array[PointT, int]
                        ) -> tuple[wp.array[PointT, int], wp.array[PointT, int]]: ...
def morton_keys_device(space: SpaceSpec[PointT], points: wp.array[PointT, int],
                       lower: wp.array[PointT, int] | None = ...,
                       upper: wp.array[PointT, int] | None = ...) -> wp.array[wp.uint64, int]: ...
def sort_permutation_device(keys: wp.array[wp.uint64, int], *, begin_bit: int = ...,
                            end_bit: int = ...) -> wp.array[wp.int32, int]: ...
def point_bounds(space: SpaceSpec[Any], points: jax.Array) -> tuple[jax.Array, jax.Array]: ...
def morton_keys(space: SpaceSpec[Any], points: jax.Array, lower: jax.Array | None = ...,
                upper: jax.Array | None = ...) -> jax.Array: ...
def sort_permutation(keys: jax.Array, *, begin_bit: int = ..., end_bit: int = ...) -> jax.Array: ...
