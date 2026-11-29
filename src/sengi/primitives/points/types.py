"""Host payload and Warp schemas for the points primitive."""
from typing import TYPE_CHECKING, NamedTuple

import jax
import warp as wp

from sengi.warp.contracts import DeviceArray, warp_struct

if TYPE_CHECKING:
    _Vec2Array = DeviceArray[wp.vec2]
    _Vec3Array = DeviceArray[wp.vec3]
else:
    _Vec2Array = wp.array(dtype=wp.vec2)
    _Vec3Array = wp.array(dtype=wp.vec3)


@warp_struct
class PointsData2:
    a: _Vec2Array


@warp_struct
class PointsData3:
    a: _Vec3Array


class PointsArrays2(NamedTuple):
    a: jax.Array


class PointsArrays3(NamedTuple):
    a: jax.Array


@warp_struct
class PointItem2:
    a: wp.vec2


@warp_struct
class PointItem3:
    a: wp.vec3
