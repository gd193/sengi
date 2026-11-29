"""Host payload and Warp schemas for the segments primitive."""
from typing import TYPE_CHECKING, NamedTuple

import jax
import warp as wp

from sengi.warp.contracts import DeviceArray, warp_struct

if TYPE_CHECKING:
    _Vec2Array = DeviceArray[wp.vec2]
    _Vec3Array = DeviceArray[wp.vec3]
    _Vec2iArray = DeviceArray[wp.vec2i]
else:
    _Vec2Array = wp.array(dtype=wp.vec2)
    _Vec3Array = wp.array(dtype=wp.vec3)
    _Vec2iArray = wp.array(dtype=wp.vec2i)


@warp_struct
class SegmentsData2:
    a: _Vec2Array
    b: _Vec2Array
    vertices: _Vec2Array
    indices: _Vec2iArray


@warp_struct
class SegmentsData3:
    a: _Vec3Array
    b: _Vec3Array
    vertices: _Vec3Array
    indices: _Vec2iArray


class SegmentsArrays2(NamedTuple):
    a: jax.Array
    b: jax.Array
    vertices: jax.Array
    indices: jax.Array


class SegmentsArrays3(NamedTuple):
    a: jax.Array
    b: jax.Array
    vertices: jax.Array
    indices: jax.Array


@warp_struct
class SegmentItem2:
    a: wp.vec2
    b: wp.vec2


@warp_struct
class SegmentItem3:
    a: wp.vec3
    b: wp.vec3
