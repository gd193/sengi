"""Static ray crossing operations."""
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

import warp as wp

from sengi.warp.contracts import (
    CapabilityFamily,
    Capability, DevicePrimitiveSpec, PrimitiveSpec, Ray, WarpFunction, WarpType, as_warp_function,
)
from sengi.util.headers import NativeHeaders, resolve_native_headers

H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")
S = TypeVar("S")


@dataclass(frozen=True)
class SingleRayOps(Generic[D]):
    """Intersect an item with a ray and return its single event."""
    intersect: WarpFunction[[Ray, float, float, D, int, bool, bool], wp.vec2]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.intersect)


@dataclass(frozen=True)
class RayIteratorOps(Generic[D, S]):
    """Return (state, time, flag) with 1 for hit, 0 for done, -1 for failure."""
    state_type: WarpType[S]
    next_hit: WarpFunction[[Ray, float, float, D, int, S, bool, bool], tuple[S, float, int]]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.next_hit)


@runtime_checkable
class _HasRay(Protocol):
    @property
    def ray(self) -> CapabilityFamily[SingleRayOps[Any]]: ...


RAY = Capability(_HasRay, lambda provider: provider.ray, SingleRayOps, specialized=True)


@runtime_checkable
class RayDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P]):
    @property
    def ray(self) -> CapabilityFamily[SingleRayOps[D]]: ...


class RayPrimitive(PrimitiveSpec[H, D, I, P], RayDevicePrimitive[D, I, P],
                       Protocol[H, D, I, P]):
    """Host-packable provider of ray operations."""

@runtime_checkable
class _HasRayIterator(Protocol):
    @property
    def ray_iterator(self) -> CapabilityFamily[RayIteratorOps[Any, Any]]: ...


RAY_ITERATOR = Capability(_HasRayIterator, lambda provider: provider.ray_iterator, RayIteratorOps, specialized=True)


@runtime_checkable
class RayIteratorDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P, S]):
    @property
    def ray_iterator(self) -> CapabilityFamily[RayIteratorOps[D, S]]: ...


class RayIteratorPrimitive(PrimitiveSpec[H, D, I, P], RayIteratorDevicePrimitive[D, I, P, S],
                       Protocol[H, D, I, P, S]):
    """Host-packable provider of ray iterator operations."""
