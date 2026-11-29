"""Segment primitive specifications."""
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray

from sengi.metrics.nearest import projected_euclidean
from sengi.geometry.packing import array_bounds, indexed_items, validate_arrays, validate_finite
from sengi.geometry.space import Space2, Space3
from sengi.primitives.segments.types import (
    SegmentItem2, SegmentItem3, SegmentsArrays2, SegmentsArrays3, SegmentsData2, SegmentsData3,
)
from sengi.primitives.spec import ArrayBoundaryPrimitive, ArrayPrimitive
from sengi.warp.arrays import load_array
from sengi.warp.contracts import Ray, as_warp_function
from sengi.warp.native import package_headers

if TYPE_CHECKING:
    from sengi.boundary.data import BoundaryCore, BoundaryCoreData, SilhouetteData, SilhouetteMeta
    from sengi.primitives.silhouette_edges.types import SilhouetteItem3


SegmentPayloadT = TypeVar("SegmentPayloadT", SegmentsArrays2, SegmentsArrays3)


def _segment_bounds(data: SegmentsArrays2 | SegmentsArrays3):
    return array_bounds(data.a, data.b)


def _segment_pack(data: SegmentPayloadT, ids: NDArray[np.integer[Any]] | jax.Array) -> SegmentPayloadT:
    indices = data.indices[ids] if data.indices.shape[0] else data.indices
    return type(data)(data.a[ids], data.b[ids], data.vertices, indices)


@wp.func
def _segment(a: wp.vec3, b: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> bool:
    low = wp.float64(0.0)
    high = wp.float64(1.0)
    for axis in range(3):
        d = wp.float64(b[axis]) - wp.float64(a[axis])
        if d == 0.0:
            if a[axis] < lo[axis] or a[axis] > hi[axis]:
                return False
        else:
            t0 = (wp.float64(lo[axis]) - wp.float64(a[axis])) / d
            t1 = (wp.float64(hi[axis]) - wp.float64(a[axis])) / d
            low = wp.max(low, wp.min(t0, t1))
            high = wp.min(high, wp.max(t0, t1))
            if low > high:
                return False
    return True


@wp.func
def segment2_intersects(data: SegmentsData2, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
    a = load_array(data.a, slot)
    b = load_array(data.b, slot)
    return _segment(wp.vec3(a[0], a[1], 0.0), wp.vec3(b[0], b[1], 0.0), lo, hi)


@wp.func
def segment3_intersects(data: SegmentsData3, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
    return _segment(load_array(data.a, slot), load_array(data.b, slot), lo, hi)


@overload
def Segments(dimension: Literal[2]) -> "ArrayBoundaryPrimitive[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, BoundaryCoreData, BoundaryCore, SilhouetteData, SilhouetteMeta, SilhouetteItem3]": ...
@overload
def Segments(dimension: Literal[3] = 3) -> ArrayPrimitive[SegmentsArrays3, SegmentsData3, SegmentItem3, wp.vec3]: ...
@overload
def Segments(dimension: int) -> ArrayPrimitive[Any, Any, Any, Any]: ...
def Segments(dimension: int = 3) -> ArrayPrimitive[Any, Any, Any, Any]:
    return _segments(dimension)


@lru_cache(maxsize=None)
def _segments(dimension: int) -> ArrayPrimitive[Any, Any, Any, Any]:
    if dimension not in (2, 3):
        raise ValueError("segments support 2D or 3D")
    space = Space2() if dimension == 2 else Space3()
    Vec = space.point_type
    Data, Payload, Item = (
        (SegmentsData2, SegmentsArrays2, SegmentItem2) if dimension == 2
        else (SegmentsData3, SegmentsArrays3, SegmentItem3)
    )
    from sengi.queries.region import RegionIntersectionPolicy

    embed = space.embed_point

    def prepare_data(*arrays: ArrayLike) -> SegmentsArrays2 | SegmentsArrays3:
        a, b = validate_arrays(arrays, dimension, 2, "segments")
        return Payload(a, b, jnp.empty((0, dimension), jnp.float32), jnp.empty((0, 2), jnp.int32))

    def prepare_indexed(vertices: ArrayLike, indices: ArrayLike) -> SegmentsArrays2 | SegmentsArrays3:
        items, connectivity = indexed_items(vertices, indices, dimension, 2)
        a, b = items[:, 0], items[:, 1]
        validate_finite((a, b))
        return Payload(jnp.asarray(a), jnp.asarray(b), jnp.asarray(vertices, dtype=jnp.float32),
                       jnp.asarray(connectivity.astype(np.int32)))

    @wp.func
    def load(data: Data, index: int):
        value = Item()
        value.a = load_array(data.a, index)
        value.b = load_array(data.b, index)
        return value

    @wp.func
    def bounds_of_item(item: Item):
        a, b = embed(item.a), embed(item.b)
        return wp.min(a, b), wp.max(a, b)

    @wp.func
    def endpoints(item: Item):
        return item.a, item.b

    @wp.func_native("return bvh::closest_segment(query, item.a, item.b);")
    def closest(query: Vec, item: Item) -> Vec: ...

    intersect = boundary_adapter = None
    if dimension == 2:
        from sengi.primitives.segments.boundary import boundary_adapter as segment_boundary_adapter

        @wp.func_native("return bvh::segment_intersection(ray, minimum, maximum, data, slot, half_open, store_times);")
        def intersect(ray: Ray, minimum: float, maximum: float,
                      data: Data, slot: int, half_open: bool, store_times: bool) -> wp.vec2: ...

        boundary_adapter = segment_boundary_adapter(space)

    primitive_type = ArrayBoundaryPrimitive if boundary_adapter is not None else ArrayPrimitive
    boundary = {} if boundary_adapter is None else {"boundary_adapter": boundary_adapter}
    native = package_headers(
        "geometry", "segment_distance.h", *(("segment_crossing.h",) if dimension == 2 else ()),
        include_owners=("primitives/segments",) if dimension == 2 else (),
    )
    return primitive_type(
        space=space, data_type=Data, item_type=Item,
        region_policy=RegionIntersectionPolicy(as_warp_function(segment2_intersects if dimension == 2 else segment3_intersects)),
        load=as_warp_function(load), bounds_of_item=as_warp_function(bounds_of_item),
        host_bounds=_segment_bounds, host_pack=_segment_pack,
        euclidean=projected_euclidean(space, Data, load, closest), segment_endpoints=as_warp_function(endpoints),
        intersect=as_warp_function(intersect) if intersect is not None else None,
        name="segments",
        prepare_data=prepare_data, prepare_indexed=prepare_indexed, native=native,
        **boundary,
    )
