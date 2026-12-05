"""Point primitive specifications."""
from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

import warp as wp
import jax
from jax.typing import ArrayLike
from numpy.typing import NDArray
import numpy as np

from sengi.metrics.nearest import EndpointOps, EuclideanOps, projected_euclidean
from sengi.geometry.boxes import box_contains_point
from sengi.geometry.packing import array_bounds, array_data, array_pack
from sengi.geometry.space import Space2, Space3
from sengi.primitives.points.types import PointsData2, PointsData3, PointsArrays2, PointsArrays3, PointItem2, PointItem3
from sengi.queries.region import RegionIntersectionPolicy
from sengi.warp.arrays import array_reader
from sengi.warp.contracts import CapabilityFamily, SpaceSpec, TraversalHints, WarpFunction, WarpType, as_warp_function


H = TypeVar("H", PointsArrays2, PointsArrays3)
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")


@dataclass(frozen=True)
class _Binding(Generic[H, D, I, P]):
    prepare_data: Callable[[ArrayLike], H]
    data_type: WarpType[D]
    item_type: WarpType[I]
    load: WarpFunction[[D, int], I]
    bounds_of_item: WarpFunction[[I], tuple[wp.vec3, wp.vec3]]
    euclidean: CapabilityFamily[EuclideanOps[D, I, P, P]]
    endpoints: EndpointOps[I, P]
    region: CapabilityFamily[RegionIntersectionPolicy[D]]


def _bind(space: SpaceSpec[P], Payload: Callable[..., H], Data: WarpType[D], Item: WarpType[I]) -> _Binding[H, D, I, P]:
    Vec, embed = space.point_type, space.embed_point
    read_point = array_reader(Vec)

    @wp.func
    def load(data: Data, index: int):
        value = Item()
        value.a = read_point(data.a, index)
        return value

    @wp.func
    def bounds_of_item(item: Item):
        point = embed(item.a)
        return point, point

    @wp.func
    def intersects(data: Data, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
        point = embed(read_point(data.a, slot))
        return box_contains_point(point, lo, hi)

    @wp.func
    def endpoints(item: Item):
        return item.a, item.a

    @wp.func
    def closest(query: Vec, item: Item):
        return item.a

    region = RegionIntersectionPolicy(as_warp_function(intersects))
    prepare = array_data(Payload, space.dimension, 1, "points")
    return _Binding(prepare, Data, Item, as_warp_function(load), as_warp_function(bounds_of_item),
                    CapabilityFamily(lambda arithmetic: projected_euclidean(space, Data, load, closest, arithmetic=arithmetic)),
                    EndpointOps(as_warp_function(endpoints)), CapabilityFamily(lambda arithmetic: region))


@dataclass(frozen=True)
class _Points(Generic[H, D, I, P]):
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

    traversal_hints = TraversalHints(grouped_leaves=True)
    native = None

    def data(self, points: ArrayLike) -> H:
        return self._binding.prepare_data(points)

    def bounds(self, data: H) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        return array_bounds(data.a)

    def pack(self, data: H, ids: NDArray[np.integer[Any]] | jax.Array) -> H:
        return array_pack(data, ids)


_SPACE2 = Space2()
_BINDING2 = _bind(_SPACE2, PointsArrays2, PointsData2, PointItem2)


@dataclass(frozen=True)
class Points2(_Points[PointsArrays2, PointsData2, PointItem2, wp.vec2]):
    """2D points."""

    @property
    def _binding(self) -> _Binding[PointsArrays2, PointsData2, PointItem2, wp.vec2]:
        return _BINDING2

    @property
    def space(self) -> Space2:
        return _SPACE2


_SPACE3 = Space3()
_BINDING3 = _bind(_SPACE3, PointsArrays3, PointsData3, PointItem3)


@dataclass(frozen=True)
class Points3(_Points[PointsArrays3, PointsData3, PointItem3, wp.vec3]):
    """3D points."""

    @property
    def _binding(self) -> _Binding[PointsArrays3, PointsData3, PointItem3, wp.vec3]:
        return _BINDING3

    @property
    def space(self) -> Space3:
        return _SPACE3
