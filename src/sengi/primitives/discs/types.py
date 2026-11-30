"""Host payload and Warp schemas for filled discs."""
from typing import TYPE_CHECKING, NamedTuple

import jax
import warp as wp

from sengi.warp.contracts import DeviceArray, warp_struct

if TYPE_CHECKING:
    _Centers = DeviceArray[wp.vec2]
    _Radii = DeviceArray[wp.float32]
else:
    _Centers = wp.array(dtype=wp.vec2)
    _Radii = wp.array(dtype=wp.float32)


class DiscsArrays2(NamedTuple):
    centers: jax.Array
    radii: jax.Array


@warp_struct
class DiscsData2:
    centers: _Centers
    radii: _Radii


@warp_struct
class DiscItem2:
    center: wp.vec2
    radius: wp.float32
