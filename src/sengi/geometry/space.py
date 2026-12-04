"""Coordinate operations selected through a primitive's static space."""
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import warp as wp

from sengi.geometry.surface import sah_measure2, sah_measure3
from sengi.util import morton
from sengi.warp.contracts import (
    DirectRayBox, PointPair, PreparedRayBox, Ray, WarpType, as_warp_function, warp_func,
)
from sengi.util.headers import NativeHeaders, package_headers


_SPACE_HEADERS = package_headers(
    "geometry", "rays.h", "box_distance.h",
    dependencies=("geometry/native/rounding.h", "geometry/native/scalars.h"),
)
_SPACE_NATIVE = _SPACE_HEADERS.merged(morton.native)

_PAIR2 = cast(WarpType[PointPair], wp.types.matrix((2, 2), wp.float32))
_PAIR3 = cast(WarpType[PointPair], wp.types.matrix((2, 3), wp.float32))


@warp_func
def _embed2(point: wp.vec2) -> wp.vec3:
    return wp.vec3(point[0], point[1], 0.0)


@warp_func
def _identity3(point: wp.vec3) -> wp.vec3:
    return point


_MORTON_CODE = "return bvh::morton_code(point, lower, scale);"


@wp.func_native(_MORTON_CODE)
def _morton_code2(point: wp.vec2, lower: wp.vec2, scale: wp.vec2) -> wp.uint64: ...


@wp.func_native(_MORTON_CODE)
def _morton_code3(point: wp.vec3, lower: wp.vec3, scale: wp.vec3) -> wp.uint64: ...


@warp_func
def _project2(point: wp.vec3) -> wp.vec2:
    return wp.vec2(point[0], point[1])


@warp_func
def _pair_row2(pair: _PAIR2, row: int) -> wp.vec2:
    return wp.vec2(pair[row, 0], pair[row, 1])


@warp_func
def _pair_row3(pair: _PAIR3, row: int) -> wp.vec3:
    return wp.vec3(pair[row, 0], pair[row, 1], pair[row, 2])


@warp_func
def _prepare_ray(origin: wp.vec3, direction: wp.vec3, components: wp.vec3) -> Ray:
    ray = Ray()
    ray.origin = origin
    ray.direction = direction
    ray.fast = wp.min(wp.abs(components)) >= 1.e-20
    if ray.fast:
        ray.inverse = wp.cw_div(wp.vec3(1.0), components)
    ax, ay, az = wp.abs(direction[0]), wp.abs(direction[1]), wp.abs(direction[2])
    # Fixed component accesses let CUDA keep the vectors in registers. Strict
    # comparisons choose the first axis when magnitudes tie.
    if az > (ay if ay > ax else ax):
        ray.dominant_axis = 2
        ray.frame_origin = origin
        ray.frame_direction = direction
    elif ay > ax:
        ray.dominant_axis = 1
        ray.frame_origin = wp.vec3(origin[2], origin[0], origin[1])
        ray.frame_direction = wp.vec3(direction[2], direction[0], direction[1])
    else:
        ray.dominant_axis = 0
        ray.frame_origin = wp.vec3(origin[1], origin[2], origin[0])
        ray.frame_direction = wp.vec3(direction[1], direction[2], direction[0])
    frame = ray.frame_direction
    ray.shear = wp.vec2(frame[0] / frame[2], frame[1] / frame[2])
    return ray


@warp_func
def _prepare_ray2(origin: wp.vec2, direction: wp.vec2) -> Ray:
    return _prepare_ray(_embed2(origin), _embed2(direction),
                        wp.vec3(direction[0], direction[1], 1.0))


@warp_func
def _prepare_ray3(origin: wp.vec3, direction: wp.vec3) -> Ray:
    return _prepare_ray(origin, direction, direction)


@wp.func_native("return bvh::ray_box<2>(ray, lower, upper, minimum, maximum);")
def _ray_box2(ray: Ray, lower: wp.vec3, upper: wp.vec3, minimum: float, maximum: float) -> wp.vec2: ...


@wp.func_native("return bvh::ray_box<3>(ray, lower, upper, minimum, maximum);")
def _ray_box3(ray: Ray, lower: wp.vec3, upper: wp.vec3, minimum: float, maximum: float) -> wp.vec2: ...


@wp.func_native("return bvh::first_ray_inverse(ray);")
def _first_ray_inverse(ray: Ray) -> wp.vec3: ...


@wp.func_native("return bvh::first_ray_box(ray, inverse, lower, upper, minimum, maximum);")
def _first_ray_box(ray: Ray, inverse: wp.vec3, lower: wp.vec3, upper: wp.vec3,
                   minimum: float, maximum: float) -> wp.vec2: ...


_VALID_RAY = "return bvh::valid_ray(origin, direction, minimum, maximum, excluded, count, line, exclusion);"


@wp.func_native(_VALID_RAY)
def _valid_ray2(origin: wp.vec2, direction: wp.vec2, minimum: float, maximum: float,
                excluded: int, count: int, line: bool, exclusion: bool) -> bool: ...


@wp.func_native(_VALID_RAY)
def _valid_ray3(origin: wp.vec3, direction: wp.vec3, minimum: float, maximum: float,
                excluded: int, count: int, line: bool, exclusion: bool) -> bool: ...


@warp_func
def _first_ray_needs_fallback(inverse: wp.vec3) -> bool:
    return wp.isnan(inverse[0])


@warp_func
def _box_score2(query: wp.vec2, lower: wp.vec3, upper: wp.vec3) -> float:
    x = wp.min(wp.max(query[0], lower[0]), upper[0])-query[0]
    y = wp.min(wp.max(query[1], lower[1]), upper[1])-query[1]
    return x*x+y*y


@warp_func
def _box_score3(query: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> float:
    score = _box_score2(_project2(query), lower, upper)
    z = wp.min(wp.max(query[2], lower[2]), upper[2])-query[2]
    return score+z*z


@wp.func_native("return bvh::conservative_box_score(query, lower, upper);")
def _conservative_box_score2(query: wp.vec2, lower: wp.vec3, upper: wp.vec3) -> float: ...


@wp.func_native("return bvh::conservative_box_score(query, lower, upper);")
def _conservative_box_score3(query: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> float: ...


def _box_distance_sq(Vec, axes):
    @warp_func
    def distance_sq(query: Vec, lower: wp.vec3, upper: wp.vec3) -> float:
        distance2 = float(0.0)
        for axis in range(wp.static(axes)):
            delta = wp.max(wp.max(lower[axis]-query[axis], 0.0), query[axis]-upper[axis])
            distance2 += delta*delta
        return distance2

    return distance_sq


def _positive_x_ray(Vec, axes):
    @warp_func
    def overlaps(query: Vec, lower: wp.vec3, upper: wp.vec3) -> bool:
        eligible = query[0] <= upper[0]
        for axis in range(1, wp.static(axes)):
            eligible = eligible and query[axis] >= lower[axis] and query[axis] <= upper[axis]
        return eligible

    return overlaps


@dataclass(frozen=True, init=False)
class Space2:
    """Planar float32 points embedded at z=0 in BVH storage."""

    dimension: Literal[2] = 2
    point_type: WarpType[wp.vec2] = wp.vec2
    point_shape: tuple[int] = (2,)
    point_pair_shape: tuple[Literal[2], int] = (2, 2)
    point_pair_type: WarpType[PointPair] = _PAIR2
    embed_point = _embed2
    embed_direction = _embed2
    project_point = _project2
    morton_bits: Literal[48] = 48
    morton_code = as_warp_function(_morton_code2)
    point_pair_row = _pair_row2
    prepare_ray = _prepare_ray2
    ray_box = DirectRayBox("interval", as_warp_function(_ray_box2), native=_SPACE_HEADERS)
    forward_ray_box = ray_box
    valid_ray = as_warp_function(_valid_ray2)
    conservative_box_score = as_warp_function(_conservative_box_score2)
    # Use the directed score for both Euclidean candidate paths in this space.
    box_score = conservative_box_score
    box_distance_sq = _box_distance_sq(wp.vec2, 2)
    positive_x_ray_overlaps_box = _positive_x_ray(wp.vec2, 2)
    native: NativeHeaders = _SPACE_NATIVE
    sah_measure_for = staticmethod(sah_measure2)

    def embed_points_np(self, points: np.ndarray) -> np.ndarray:
        return np.pad(points, ((0, 0), (0, 1)))

    def project_points_np(self, points: np.ndarray) -> np.ndarray:
        return points[:, :2]


@dataclass(frozen=True, init=False)
class Space3:
    """Spatial float32 points stored directly in BVH node boxes."""

    dimension: Literal[3] = 3
    point_type: WarpType[wp.vec3] = wp.vec3
    point_shape: tuple[int] = (3,)
    point_pair_shape: tuple[Literal[2], int] = (2, 3)
    point_pair_type: WarpType[PointPair] = _PAIR3
    embed_point = _identity3
    embed_direction = _identity3
    project_point = _identity3
    morton_bits: Literal[63] = 63
    morton_code = as_warp_function(_morton_code3)
    point_pair_row = _pair_row3
    prepare_ray = _prepare_ray3
    ray_box = DirectRayBox("interval", as_warp_function(_ray_box3), native=_SPACE_HEADERS)
    forward_ray_box = PreparedRayBox(
        "forward_inverse", wp.vec3, as_warp_function(_first_ray_inverse),
        _first_ray_needs_fallback, as_warp_function(_first_ray_box), ray_box.intersect, native=_SPACE_HEADERS,
    )
    valid_ray = as_warp_function(_valid_ray3)
    box_score = _box_score3
    conservative_box_score = as_warp_function(_conservative_box_score3)
    box_distance_sq = _box_distance_sq(wp.vec3, 3)
    positive_x_ray_overlaps_box = _positive_x_ray(wp.vec3, 3)
    native: NativeHeaders = _SPACE_NATIVE
    sah_measure_for = staticmethod(sah_measure3)

    def embed_points_np(self, points: np.ndarray) -> np.ndarray:
        return points

    def project_points_np(self, points: np.ndarray) -> np.ndarray:
        return points
