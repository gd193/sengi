"""Host payload and Warp schemas for the silhouette edges primitive."""
from typing import TYPE_CHECKING, NamedTuple

import jax
import warp as wp

from sengi.warp.contracts import DeviceArray, warp_struct

if TYPE_CHECKING:
    _Vec3Array = DeviceArray[wp.vec3]
else:
    _Vec3Array = wp.array(dtype=wp.vec3)


@warp_struct
class SilhouetteEdgesData3:
    a: _Vec3Array
    b: _Vec3Array
    n0: _Vec3Array
    n1: _Vec3Array


class SilhouetteEdgesArrays3(NamedTuple):
    a: jax.Array
    b: jax.Array
    n0: jax.Array
    n1: jax.Array


@warp_struct
class SilhouetteItem3:
    a: wp.vec3
    b: wp.vec3
    n0: wp.vec3
    n1: wp.vec3
