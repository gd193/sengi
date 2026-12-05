"""Filled discs in the planar space."""
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray

from sengi.geometry.packing import array_pack, validate_arrays, validate_finite
from sengi.geometry.point_operations import POINT_OPERATIONS_HEADERS
from sengi.geometry.space import Space2
from sengi.metrics.nearest import EuclideanOps, point_finalizer, slot_evaluator
from sengi.primitives.discs.types import DiscItem2, DiscsArrays2, DiscsData2
from sengi.queries.domain import SingleRayOps
from sengi.queries.region import RegionIntersectionPolicy
from sengi.util.headers import package_headers
from sengi.warp.contracts import CapabilityFamily, Ray, WarpType, as_warp_function, warp_func


_SPACE = Space2()
_HEADERS = package_headers(
    "primitives/discs", "disc.h",
    dependencies=("geometry/native/box_distance.h", "geometry/native/rounding.h"),
).merged(POINT_OPERATIONS_HEADERS)


@warp_func
def _load(data: DiscsData2, slot: int) -> DiscItem2:
    return DiscItem2(data.centers[slot], data.radii[slot])


@wp.func_native("return bvh::disc_lower(item.center, item.radius);")
def _lower(item: DiscItem2) -> wp.vec3: ...


@wp.func_native("return bvh::disc_upper(item.center, item.radius);")
def _upper(item: DiscItem2) -> wp.vec3: ...


@warp_func
def _bounds(item: DiscItem2) -> tuple[wp.vec3, wp.vec3]:
    return _lower(item), _upper(item)


def _euclidean(arithmetic):
    @wp.func_native(f"return bvh::project_disc<{arithmetic.native_type}>(query, item);")
    def evaluate_native(query: wp.vec2, item: DiscItem2) -> wp.vec3: ...

    @warp_func
    def evaluate(query: wp.vec2, item: DiscItem2, limit: float) -> tuple[wp.vec2, float]:
        result = evaluate_native(query, item)
        return wp.vec2(result[0], result[1]), result[2]

    return EuclideanOps(
        wp.vec2, _SPACE.conservative_box_score,
        as_warp_function(slot_evaluator(wp.vec2, DiscsData2, _load, evaluate)),
        evaluate, as_warp_function(point_finalizer(wp.vec2, DiscsData2, wp.vec2)),
        native=_HEADERS.merged(_SPACE.native),
    )


def _region(arithmetic):
    @wp.func_native(f"return bvh::disc_intersects<{arithmetic.native_type}>(item, lo, hi);")
    def intersects(item: DiscItem2, lo: wp.vec3, hi: wp.vec3) -> bool: ...

    @warp_func
    def region(data: DiscsData2, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
        return intersects(_load(data, slot), lo, hi)

    return RegionIntersectionPolicy(region, native=_HEADERS)


def _ray(arithmetic):
    @wp.func_native(f"return bvh::disc_crossing<{arithmetic.native_type}>(ray, item, lo, hi, store_times);")
    def crossing(ray: Ray, item: DiscItem2, lo: float, hi: float, store_times: bool) -> wp.vec2: ...

    @warp_func
    def intersect(ray: Ray, minimum: float, maximum: float, data: DiscsData2, slot: int,
                  half_open: bool, store_times: bool) -> wp.vec2:
        return crossing(ray, _load(data, slot), minimum, maximum, store_times)

    return SingleRayOps(intersect, native=_HEADERS)


def _host_outward(centers: NDArray[np.float64], offsets: NDArray[np.float64],
                  direction: float) -> NDArray[np.float32]:
    total = centers + offsets
    residual = total - centers
    error = (centers - (total - residual)) + (offsets - residual)
    with np.errstate(over="ignore"):
        rounded = total.astype(np.float32)
        delta = total - rounded
        move = direction * np.where(delta == 0.0, error, delta) > 0.0
        rounded[move] = np.nextafter(rounded[move], np.float32(direction * np.inf))
    return rounded


@dataclass(frozen=True)
class Discs2:
    """Filled discs with finite float32 centers and nonnegative radii."""

    space = _SPACE
    data_type: ClassVar[WarpType[DiscsData2]] = DiscsData2
    item_type: ClassVar[WarpType[DiscItem2]] = DiscItem2
    load = _load
    bounds_of_item = _bounds
    native = _HEADERS
    euclidean = CapabilityFamily(_euclidean)
    ray = CapabilityFamily(_ray)
    region = CapabilityFamily(_region)

    def data(self, centers: ArrayLike, radii: ArrayLike) -> DiscsArrays2:
        (centers,) = validate_arrays((centers,), self.space.dimension, 1, "discs")
        radii = jnp.asarray(radii, dtype=jnp.float32)
        if radii.shape != (centers.shape[0],):
            raise ValueError("disc radii must have shape (N,)")
        validate_finite((radii,))
        if np.any(np.asarray(radii) < 0.0):
            raise ValueError("disc radii must be nonnegative")
        data = DiscsArrays2(centers, radii)
        self.bounds(data)
        return data

    def bounds(self, data: DiscsArrays2) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        centers = np.asarray(data.centers, dtype=np.float64)
        radii = np.asarray(data.radii, dtype=np.float64)[:, None]
        lower, upper = _host_outward(centers, -radii, -1.0), _host_outward(centers, radii, 1.0)
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError("disc bounds must have a finite float32 enclosure")
        return lower, upper

    def pack(self, data: DiscsArrays2, ids: NDArray[np.integer[Any]] | jax.Array) -> DiscsArrays2:
        return array_pack(data, ids)
