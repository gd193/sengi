"""Segment primitive specifications."""
from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray

from sengi.metrics.nearest import EndpointOps, EuclideanOps, projected_euclidean
from sengi.geometry.packing import array_bounds, indexed_items, validate_arrays, validate_finite
from sengi.geometry.space import Space2, Space3
from sengi.primitives.segments.types import (
    SegmentItem2, SegmentItem3, SegmentsArrays2, SegmentsArrays3, SegmentsData2, SegmentsData3,
)
from sengi.queries.region import RegionIntersectionPolicy
from sengi.warp.arrays import array_reader
from sengi.warp.contracts import CapabilityFamily, Ray, SpaceSpec, WarpFunction, WarpType, as_warp_function
from sengi.util.headers import package_headers
from sengi.queries.domain import SingleRayOps
from sengi.primitives.segments import boundary

H = TypeVar("H", SegmentsArrays2, SegmentsArrays3)
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")


@dataclass(frozen=True)
class _Binding(Generic[H, D, I, P]):
    payload: Callable[..., H]
    data_type: WarpType[D]
    item_type: WarpType[I]
    load: WarpFunction[[D, int], I]
    bounds_of_item: WarpFunction[[I], tuple[wp.vec3, wp.vec3]]
    euclidean: CapabilityFamily[EuclideanOps[D, I, P, P]]
    endpoints: EndpointOps[I, P]
    region: CapabilityFamily[RegionIntersectionPolicy[D]]


_SEGMENT_DISTANCE_HEADERS = package_headers("geometry", "segment_distance.h")
_SEGMENT_REGION_HEADERS = package_headers("primitives/segments", "segment_region.h")


def _bind(space: SpaceSpec[P], Payload: Callable[..., H], Data: WarpType[D], Item: WarpType[I]) -> _Binding[H, D, I, P]:
    Vec, embed = space.point_type, space.embed_point
    read_point = array_reader(Vec)

    @wp.func
    def load(data: Data, index: int):
        value = Item()
        value.a = read_point(data.a, index)
        value.b = read_point(data.b, index)
        return value

    @wp.func
    def bounds_of_item(item: Item):
        a, b = embed(item.a), embed(item.b)
        return wp.min(a, b), wp.max(a, b)

    @wp.func
    def endpoints(item: Item):
        return item.a, item.b

    def region(arithmetic):
        @wp.func_native(f"return bvh::segment_intersects<{arithmetic.native_type}>(a, b, lo, hi);")
        def test(a: wp.vec3, b: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> bool: ...

        @wp.func
        def intersects(data: Data, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
            return test(embed(read_point(data.a, slot)), embed(read_point(data.b, slot)), lo, hi)

        return RegionIntersectionPolicy(as_warp_function(intersects), native=_SEGMENT_REGION_HEADERS.merged(arithmetic.native))

    def euclidean(arithmetic):
        @wp.func_native(f"return bvh::closest_segment<{arithmetic.native_type}>(query, item.a, item.b);")
        def closest(query: Vec, item: Item) -> Vec: ...

        return projected_euclidean(space, Data, load, closest, arithmetic=arithmetic,
                                   native=_SEGMENT_DISTANCE_HEADERS)

    return _Binding(Payload, Data, Item, as_warp_function(load), as_warp_function(bounds_of_item),
                    CapabilityFamily(euclidean), EndpointOps(as_warp_function(endpoints)),
                    CapabilityFamily(region))


@dataclass(frozen=True)
class _Segments(Generic[H, D, I, P]):
    @property
    def _binding(self) -> _Binding[H, D, I, P]:
        raise NotImplementedError

    @property
    def data_type(self) -> WarpType[D]:
        return self._binding.data_type

    @property
    def item_type(self) -> WarpType[I]:
        return self._binding.item_type

    @property
    def load(self) -> WarpFunction[[D, int], I]:
        return self._binding.load

    @property
    def bounds_of_item(self) -> WarpFunction[[I], tuple[wp.vec3, wp.vec3]]:
        return self._binding.bounds_of_item

    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[D, I, P, P]]:
        return self._binding.euclidean

    @property
    def endpoints(self) -> EndpointOps[I, P]:
        return self._binding.endpoints

    @property
    def region(self) -> CapabilityFamily[RegionIntersectionPolicy[D]]:
        return self._binding.region

    def data(self, starts: ArrayLike, ends: ArrayLike) -> H:
        dimension = self.space.dimension
        a, b = validate_arrays((starts, ends), dimension, 2, "segments")
        return self._binding.payload(a, b, jnp.empty((0, dimension), jnp.float32), jnp.empty((0, 2), jnp.int32))

    def indexed(self, vertices: ArrayLike, indices: ArrayLike) -> H:
        items, connectivity = indexed_items(vertices, indices, self.space.dimension, 2)
        a, b = items[:, 0], items[:, 1]
        validate_finite((a, b))
        return self._binding.payload(jnp.asarray(a), jnp.asarray(b), jnp.asarray(vertices, dtype=jnp.float32),
                                     jnp.asarray(connectivity.astype(np.int32)))

    def bounds(self, data: H) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        return array_bounds(data.a, data.b)

    def pack(self, data: H, ids: NDArray[np.integer[Any]] | jax.Array) -> H:
        indices = data.indices[ids] if data.indices.shape[0] else data.indices
        return self._binding.payload(data.a[ids], data.b[ids], data.vertices, indices)


def _ray(arithmetic):
    @wp.func_native(f"""
        return bvh::segment_intersection<{arithmetic.native_type}>(
            ray, minimum, maximum, data, slot, half_open, store_times);
    """)
    def intersect(ray: Ray, minimum: float, maximum: float,
                  data: SegmentsData2, slot: int, half_open: bool, store_times: bool) -> wp.vec2: ...

    return SingleRayOps(as_warp_function(intersect), native=_SEGMENT_RAY_HEADERS.merged(arithmetic.native))


_SEGMENT_RAY_HEADERS = package_headers(
    "primitives/segments", "segment_crossing.h",
    dependencies=("geometry/native/ray_precision.h", "geometry/native/rays.h", "geometry/native/scalars.h"),
)


_SPACE2 = Space2()
_BINDING2 = _bind(_SPACE2, SegmentsArrays2, SegmentsData2, SegmentItem2)


@dataclass(frozen=True)
class Segments2(_Segments[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2]):
    """2D segments."""

    @property
    def _binding(self) -> _Binding[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2]:
        return _BINDING2

    @property
    def space(self) -> Space2:
        return _SPACE2

    native = None
    ray = CapabilityFamily(_ray)
    boundary_preparation = boundary.PREPARATION
    silhouette_features = boundary.FEATURES
    classification = boundary.CLASSIFY
    measure = boundary.MEASURE
    robin_geometry = boundary.robin_geometry(_BINDING2.load)


_SPACE3 = Space3()
_BINDING3 = _bind(_SPACE3, SegmentsArrays3, SegmentsData3, SegmentItem3)


@dataclass(frozen=True)
class Segments3(_Segments[SegmentsArrays3, SegmentsData3, SegmentItem3, wp.vec3]):
    """3D segments."""

    @property
    def _binding(self) -> _Binding[SegmentsArrays3, SegmentsData3, SegmentItem3, wp.vec3]:
        return _BINDING3

    @property
    def space(self) -> Space3:
        return _SPACE3

    native = None
