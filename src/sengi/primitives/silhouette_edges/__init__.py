"""Silhouette-edge primitive specification."""
from dataclasses import dataclass

import jax
import numpy as np
from jax.typing import ArrayLike
from numpy.typing import NDArray

import warp as wp

from sengi.metrics.nearest import AdjacentNormalOps, EndpointOps, projected_euclidean
from sengi.geometry.packing import array_bounds, array_data, array_pack
from sengi.geometry.space import Space3
from sengi.primitives.silhouette_edges.types import (
    SilhouetteEdgesArrays3, SilhouetteEdgesData3, SilhouetteItem3,
)
from sengi.warp.arrays import array_reader
from sengi.warp.contracts import CapabilityFamily, as_warp_function
from sengi.util.headers import package_headers


_read_point = array_reader(wp.vec3)


@wp.func
def load(data: SilhouetteEdgesData3, index: int) -> SilhouetteItem3:
    value = SilhouetteItem3()
    value.a = _read_point(data.a, index)
    value.b = _read_point(data.b, index)
    value.n0 = _read_point(data.n0, index)
    value.n1 = _read_point(data.n1, index)
    return value


@wp.func
def bounds_of_item(item: SilhouetteItem3) -> tuple[wp.vec3, wp.vec3]:
    return wp.min(item.a, item.b), wp.max(item.a, item.b)


def _euclidean(arithmetic):
    @wp.func_native(f"return bvh::closest_segment<{arithmetic.native_type}>(query, item.a, item.b);")
    def closest(query: wp.vec3, item: SilhouetteItem3) -> wp.vec3: ...

    return projected_euclidean(_SPACE, SilhouetteEdgesData3, load, closest,
                               arithmetic=arithmetic, native=_SEGMENT_DISTANCE_HEADERS)


@wp.func
def endpoints(item: SilhouetteItem3):
    return item.a, item.b

@wp.func
def normal_sides(item: SilhouetteItem3):
    return item.a, item.n0, item.n1

_SPACE = Space3()
_SEGMENT_DISTANCE_HEADERS = package_headers("geometry", "segment_distance.h")
_PREPARE_DATA = array_data(SilhouetteEdgesArrays3, 3, 4, "silhouette_edges")


@dataclass(frozen=True)
class SilhouetteEdges3:
    """3D line segments with two incident normals."""

    space = _SPACE
    data_type = SilhouetteEdgesData3
    item_type = SilhouetteItem3
    load = as_warp_function(load)
    bounds_of_item = as_warp_function(bounds_of_item)
    euclidean = CapabilityFamily(_euclidean)
    endpoints = EndpointOps(as_warp_function(endpoints))
    adjacent_normals = AdjacentNormalOps(as_warp_function(normal_sides))
    native = None

    def data(self, starts: ArrayLike, ends: ArrayLike, normal0: ArrayLike, normal1: ArrayLike) -> SilhouetteEdgesArrays3:
        return _PREPARE_DATA(starts, ends, normal0, normal1)

    def bounds(self, data: SilhouetteEdgesArrays3) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        return array_bounds(data.a, data.b)

    def pack(self, data: SilhouetteEdgesArrays3, ids: NDArray | jax.Array) -> SilhouetteEdgesArrays3:
        return array_pack(data, ids)
