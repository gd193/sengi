"""Point primitive specifications."""
from functools import lru_cache
from typing import Any, Literal, overload

import warp as wp

from sengi.metrics.nearest import projected_euclidean
from sengi.geometry.packing import array_bounds, array_data, array_pack
from sengi.geometry.space import Space2, Space3
from sengi.primitives.points.types import PointsData2, PointsData3, PointsArrays2, PointsArrays3, PointItem2, PointItem3
from sengi.primitives.spec import ArrayPrimitive
from sengi.warp.arrays import load_array
from sengi.warp.contracts import TraversalHints, as_warp_function


@wp.func
def _inside(p: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> bool:
    return (lo[0] <= p[0] and p[0] <= hi[0] and
            lo[1] <= p[1] and p[1] <= hi[1] and
            lo[2] <= p[2] and p[2] <= hi[2])


@wp.func
def point2_intersects(data: PointsData2, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
    a = load_array(data.a, slot)
    return _inside(wp.vec3(a[0], a[1], 0.0), lo, hi)


@wp.func
def point3_intersects(data: PointsData3, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
    return _inside(load_array(data.a, slot), lo, hi)


def _point_bounds(data: PointsArrays2 | PointsArrays3):
    return array_bounds(data.a)


@overload
def Points(dimension: Literal[2]) -> ArrayPrimitive[PointsArrays2, PointsData2, PointItem2, wp.vec2]: ...
@overload
def Points(dimension: Literal[3] = 3) -> ArrayPrimitive[PointsArrays3, PointsData3, PointItem3, wp.vec3]: ...
@overload
def Points(dimension: int) -> ArrayPrimitive[Any, Any, Any, Any]: ...
def Points(dimension: int = 3) -> ArrayPrimitive[Any, Any, Any, Any]:
    return _points(dimension)


@lru_cache(maxsize=None)
def _points(dimension: int) -> ArrayPrimitive[Any, Any, Any, Any]:
    if dimension not in (2, 3):
        raise ValueError("points support 2D or 3D")
    space = Space2() if dimension == 2 else Space3()
    Vec = space.point_type
    Data, Payload, Item = (
        (PointsData2, PointsArrays2, PointItem2) if dimension == 2
        else (PointsData3, PointsArrays3, PointItem3)
    )
    from sengi.queries.region import RegionIntersectionPolicy

    embed = space.embed_point

    @wp.func
    def load(data: Data, index: int):
        value = Item()
        value.a = load_array(data.a, index)
        return value

    @wp.func
    def bounds_of_item(item: Item):
        point = embed(item.a)
        return point, point

    @wp.func
    def endpoints(item: Any):
        return item.a, item.a

    @wp.func
    def closest(query: Vec, item: Any):
        return item.a

    return ArrayPrimitive(
        space=space, data_type=Data, item_type=Item,
        region_policy=RegionIntersectionPolicy(as_warp_function(point2_intersects if dimension == 2 else point3_intersects)),
        load=as_warp_function(load), bounds_of_item=as_warp_function(bounds_of_item),
        host_bounds=_point_bounds, host_pack=array_pack,
        euclidean=projected_euclidean(space, Data, load, closest), segment_endpoints=as_warp_function(endpoints),
        traversal_hints=TraversalHints(grouped_leaves=True), name="points",
        prepare_data=array_data(Payload, dimension, 1, "points"),
    )
