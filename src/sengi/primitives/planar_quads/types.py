"""Indexed float32 corners and device schemas for convex planar quads."""
from typing import TYPE_CHECKING, NamedTuple

import jax
import warp as wp

from sengi.warp.contracts import DeviceArray, warp_struct

if TYPE_CHECKING:
    _Vec3Array = DeviceArray[wp.vec3]
    _Vec4iArray = DeviceArray[wp.vec4i]
else:
    _Vec3Array = wp.array(dtype=wp.vec3)
    _Vec4iArray = wp.array(dtype=wp.vec4i)


@warp_struct
class PlanarQuadsData3:
    a: _Vec3Array
    b: _Vec3Array
    c: _Vec3Array
    d: _Vec3Array
    vertices: _Vec3Array
    indices: _Vec4iArray


class PlanarQuadsArrays3(NamedTuple):
    a: jax.Array
    b: jax.Array
    c: jax.Array
    d: jax.Array
    vertices: jax.Array
    indices: jax.Array


@warp_struct
class PlanarQuadItem3:
    a: wp.vec3
    b: wp.vec3
    c: wp.vec3
    d: wp.vec3
