"""Host payload and Warp schemas for the triangles primitive."""
from typing import TYPE_CHECKING, NamedTuple

import jax
import warp as wp

from sengi.warp.contracts import DeviceArray, warp_struct

if TYPE_CHECKING:
    _Vec3Array = DeviceArray[wp.vec3]
    _Vec3iArray = DeviceArray[wp.vec3i]
else:
    _Vec3Array = wp.array(dtype=wp.vec3)
    _Vec3iArray = wp.array(dtype=wp.vec3i)


@warp_struct
class TrianglesData3:
    a: _Vec3Array
    e1: _Vec3Array
    e2: _Vec3Array
    vertices: _Vec3Array
    indices: _Vec3iArray
    b: _Vec3Array
    c: _Vec3Array


class TrianglesArrays3(NamedTuple):
    a: jax.Array
    e1: jax.Array
    e2: jax.Array
    vertices: jax.Array
    indices: jax.Array
    b: jax.Array
    c: jax.Array


@warp_struct
class TriangleItem3:
    """Indexed vertices and the packed float32 edge vectors used by callbacks."""

    a: wp.vec3
    e1: wp.vec3
    e2: wp.vec3
    b: wp.vec3
    c: wp.vec3
