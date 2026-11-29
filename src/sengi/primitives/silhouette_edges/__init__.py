"""Silhouette-edge primitive specification."""
from functools import lru_cache

import warp as wp

from sengi.metrics.nearest import projected_euclidean
from sengi.geometry.packing import array_bounds, array_data, array_pack
from sengi.geometry.space import Space3
from sengi.primitives.silhouette_edges.types import (
    SilhouetteEdgesArrays3, SilhouetteEdgesData3, SilhouetteItem3,
)
from sengi.primitives.spec import ArrayPrimitive
from sengi.warp.arrays import load_array
from sengi.warp.contracts import as_warp_function
from sengi.warp.native import package_headers


@wp.func
def load(data: SilhouetteEdgesData3, index: int) -> SilhouetteItem3:
    value = SilhouetteItem3()
    value.a = load_array(data.a, index)
    value.b = load_array(data.b, index)
    value.n0 = load_array(data.n0, index)
    value.n1 = load_array(data.n1, index)
    return value


@wp.func
def bounds_of_item(item: SilhouetteItem3) -> tuple[wp.vec3, wp.vec3]:
    return wp.min(item.a, item.b), wp.max(item.a, item.b)


def _silhouette_edge_bounds(data: SilhouetteEdgesArrays3):
    return array_bounds(data.a, data.b)


@lru_cache(maxsize=None)
def SilhouetteEdges() -> ArrayPrimitive[SilhouetteEdgesArrays3, SilhouetteEdgesData3, SilhouetteItem3, wp.vec3]:
    Data, Payload, Item = SilhouetteEdgesData3, SilhouetteEdgesArrays3, SilhouetteItem3

    @wp.func_native("return bvh::closest_segment(query, item.a, item.b);")
    def closest(query: wp.vec3, item: Item) -> wp.vec3: ...

    @wp.func
    def endpoints(item: Item):
        return item.a, item.b

    @wp.func
    def normal_sides(item: Item):
        return item.a, item.n0, item.n1

    return ArrayPrimitive(
        space=Space3(), data_type=Data, item_type=Item,
        load=as_warp_function(load), bounds_of_item=as_warp_function(bounds_of_item),
        host_bounds=_silhouette_edge_bounds, host_pack=array_pack,
        euclidean=projected_euclidean(Space3(), Data, load, closest), segment_endpoints=as_warp_function(endpoints),
        normal_sides=as_warp_function(normal_sides), name="silhouette_edges",
        prepare_data=array_data(Payload, 3, 4, "silhouette_edges"),
        native=package_headers("geometry", "segment_distance.h"),
    )
