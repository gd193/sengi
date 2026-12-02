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
from sengi.geometry.space import Space2
from sengi.metrics.nearest import EuclideanOps, point_finalizer, slot_evaluator
from sengi.primitives.discs.predicates import (
    MAGNITUDE_FILTER, SIGN_FILTER, exact_point_difference, linear_dot, quadratic_difference,
)
from sengi.primitives.discs.types import DiscItem2, DiscsArrays2, DiscsData2
from sengi.queries.domain import SingleRayOps
from sengi.queries.region import RegionIntersectionPolicy
from sengi.warp.contracts import Ray, WarpType, as_warp_function, warp_func


_SPACE = Space2()
_EMBED = _SPACE.embed_point
_SCORE = _SPACE.conservative_box_score
_MIN_STEP = wp.constant(2.0 ** -149)
_STEP_SCALE_THRESHOLD = wp.constant(2.0 ** -100)
_STEP_SCALE_UP = wp.constant(2.0 ** 24)
_STEP_SCALE_DOWN = wp.constant(2.0 ** -24)
_STEP_FRACTION = wp.constant(5.0 * 2.0 ** -26)
_FLOAT_FILTER = wp.constant(32.0 * 2.0 ** -24)
_FLOAT_NORMAL = wp.constant(2.0 ** -126)
_UNDERFLOW_ERROR = wp.constant(4.0 * 2.0 ** -126)
_OVERFLOW_CHECK = wp.constant(2.0 ** 127)
_MAX_TIME = wp.constant(2.0 ** 128 - 2.0 ** 104)
_TIME_MIDPOINT = wp.constant(wp.float64(2.0 ** 128 - 2.0 ** 103))
_TIME_MIDPOINT_MARGIN = wp.constant(wp.float64(2.0 ** 101))


@warp_func
def _load(data: DiscsData2, slot: int) -> DiscItem2:
    return DiscItem2(data.centers[slot], data.radii[slot])


@wp.func
def _adjacent(value: wp.float32, direction: wp.float32) -> wp.float32:
    # The subnormal grid extends one step on both sides of the smallest
    # normal number. Scale other small values until the step is normal.
    magnitude = wp.abs(value)
    if magnitude <= _FLOAT_NORMAL:
        return value + direction * _MIN_STEP
    scale = wp.where(magnitude < _STEP_SCALE_THRESHOLD, _STEP_SCALE_UP, 1.0)
    inverse = wp.where(magnitude < _STEP_SCALE_THRESHOLD, _STEP_SCALE_DOWN, 1.0)
    scaled = value * scale
    # 5/8 of the upward spacing at the start of a binade. Across the
    # binade, the step is strictly between half and 1.5 adjacent spacings,
    # including the smaller spacing toward zero at a power of two.
    step = wp.abs(scaled) * _STEP_FRACTION
    return (scaled + direction * step) * inverse


@warp_func
def _outward(center: wp.float32, offset: wp.float32, direction: wp.float32) -> wp.float32:
    # FastTwoSum in binary32. The larger operand comes first, and packing
    # guarantees a finite enclosing box, so the residual is exact.
    center_larger = wp.abs(center) >= wp.abs(offset)
    large = wp.where(center_larger, center, offset)
    small = wp.where(center_larger, offset, center)
    rounded = center + offset
    residual = small - (rounded - large)
    if direction * residual > 0.0:
        return _adjacent(rounded, direction)
    return rounded


@warp_func
def _bounds(item: DiscItem2) -> tuple[wp.vec3, wp.vec3]:
    x, y = item.center[0], item.center[1]
    r = item.radius
    low = wp.vec2(_outward(x, -r, -1.0), _outward(y, -r, -1.0))
    high = wp.vec2(_outward(x, r, 1.0), _outward(y, r, 1.0))
    return _EMBED(low), _EMBED(high)


@wp.func
def _point_difference(query: wp.vec2, center: wp.vec2, radius: wp.float32,
                      squared: wp.float64, radius_sq: wp.float64) -> wp.float64:
    excess = squared - radius_sq
    if wp.abs(excess) < SIGN_FILTER * (squared + radius_sq):
        return exact_point_difference(query, center, radius)
    return excess


@wp.func
def _project_coordinate(center: wp.float64, other: wp.float64, delta: wp.float64,
                        length: wp.float64, radius: wp.float64, point: wp.float64) -> wp.float32:
    signed_radius = wp.copysign(radius, delta)
    if other == wp.float64(0.0):
        return wp.float32(center + signed_radius)
    if center == -signed_radius:
        # The axial endpoint is exactly zero. Rationalize the coordinate
        # so its rounding error scales with the departure from that endpoint.
        point = -signed_radius * (other * other) / (length * (length + wp.abs(delta)))
    return wp.float32(point)


@wp.func(inline=False)
def _project_wide(query: wp.vec2, center: wp.vec2, radius: wp.float32) -> wp.vec2:
    qx, qy = wp.float64(query[0]), wp.float64(query[1])
    cx, cy = wp.float64(center[0]), wp.float64(center[1])
    dx, dy = qx - cx, qy - cy
    r = wp.float64(radius)
    # Binary64 contains the squares of every difference of finite
    # binary32 coordinates without exponent rescaling.
    squared, radius_sq = dx * dx + dy * dy, r * r
    excess = _point_difference(query, center, radius, squared, radius_sq)
    if excess <= wp.float64(0.0):
        return query
    length = wp.sqrt(squared)
    if squared <= wp.float64(4.0) * radius_sq:
        correction = excess / ((length + r) * length)
        px, py = qx - dx * correction, qy - dy * correction
    else:
        fraction = r / length
        px, py = cx + dx * fraction, cy + dy * fraction
    return wp.vec2(_project_coordinate(cx, dy, dx, length, r, px),
                   _project_coordinate(cy, dx, dy, length, r, py))


@wp.func
def _clamp_projection(point: wp.vec2, center: wp.vec2, radius: float) -> wp.vec2:
    extent = wp.vec2(radius)
    return wp.min(wp.max(point, center - extent), center + extent)


@wp.func
def _score_candidate(query: wp.vec2, point: wp.vec2) -> tuple[wp.vec2, float]:
    # Use the same directed operations for the candidate as for its node.
    # Near saturation also check the ordinary squared score used by Points2.
    embedded = _EMBED(point)
    score = _SCORE(query, embedded, embedded)
    if score >= _OVERFLOW_CHECK:
        offset = query - point
        if not wp.isfinite(wp.dot(offset, offset)):
            return point, wp.inf
    return point, score


@warp_func
def _evaluate(query: wp.vec2, item: DiscItem2, limit: float) -> tuple[wp.vec2, float]:
    point = item.center
    r = item.radius
    if r > 0.0:
        offset = query - point
        length_sq = wp.dot(offset, offset)
        radius_sq = r * r
        # Normal finite squares allow a relative error bound. Widen near
        # contact or when reconstructing a coordinate amplifies cancellation.
        if wp.isfinite(length_sq) and radius_sq >= _FLOAT_NORMAL and wp.isfinite(radius_sq):
            if length_sq < (1.0 - _FLOAT_FILTER) * radius_sq:
                return query, 0.0
            if length_sq > 1.125 * radius_sq:
                radial = offset * (r / wp.sqrt(length_sq))
                candidate = point + radial
                if (offset[0] != 0.0 and offset[1] != 0.0 and
                        wp.abs(candidate[0]) >= 0.5 * wp.abs(radial[0]) and
                        wp.abs(candidate[1]) >= 0.5 * wp.abs(radial[1])):
                    return _score_candidate(query, _clamp_projection(candidate, point, r))
        point = _clamp_projection(_project_wide(query, point, r), point, r)
    return _score_candidate(query, point)


@warp_func
def _region(data: DiscsData2, slot: int, lower: wp.vec3, upper: wp.vec3) -> bool:
    item = _load(data, slot)
    x = wp.min(wp.max(item.center[0], lower[0]), upper[0])
    y = wp.min(wp.max(item.center[1], lower[1]), upper[1])
    # Clamping leaves the center unchanged when the closed box contains it.
    if x == item.center[0] and y == item.center[1]:
        return True
    point = wp.vec2(x, y)
    offset = point - item.center
    squared = wp.dot(offset, offset)
    radius_sq = item.radius * item.radius
    excess = squared - radius_sq
    # The endpoint norm filter with zero shift. The absolute floor covers
    # gradual underflow. Overflow leaves the sign uncertified.
    error = _FLOAT_FILTER * (squared + radius_sq) + _UNDERFLOW_ERROR
    if excess < -error:
        return True
    if excess > error:
        return False
    dx = wp.float64(x) - wp.float64(item.center[0])
    dy = wp.float64(y) - wp.float64(item.center[1])
    r = wp.float64(item.radius)
    return _point_difference(point, item.center, item.radius,
                             dx * dx + dy * dy, r * r) <= wp.float64(0.0)


@wp.func
def _endpoint_offsets(origin: wp.vec2, center: wp.vec2, dx: wp.float64, dy: wp.float64,
                      time: wp.float64) -> tuple[wp.vec4d, wp.vec4d]:
    # Both float32 interval endpoints and the 25-bit overflow midpoint
    # multiply exactly by float32 directions in binary64.
    zero = wp.float64(0.0)
    x = wp.vec4d(wp.float64(origin[0]), -wp.float64(center[0]), time * dx, zero)
    y = wp.vec4d(wp.float64(origin[1]), -wp.float64(center[1]), time * dy, zero)
    return x, y


@wp.func
def _endpoint_excess(x: wp.vec4d, y: wp.vec4d, r: wp.float32) -> wp.float64:
    zero = wp.float64(0.0)
    radius = wp.vec4d(wp.float64(r), zero, zero, zero)
    return quadratic_difference(x, y, radius, SIGN_FILTER)


@wp.func(inline=False)
def _endpoint_wide(origin: wp.vec2, direction: wp.vec2, item: DiscItem2, t: float) -> int:
    dx, dy = wp.float64(direction[0]), wp.float64(direction[1])
    x, y = _endpoint_offsets(origin, item.center, dx, dy, wp.float64(t))
    zero = wp.float64(0.0)
    if _endpoint_excess(x, y, item.radius) <= zero:
        return 0
    if linear_dot(x, y, dx, dy, SIGN_FILTER) < zero:
        return -1
    return 1


@wp.func
def _endpoint(origin: wp.vec2, direction: wp.vec2, item: DiscItem2, offset: wp.vec2, t: float) -> int:
    shift = t * direction
    point = offset + shift
    extent = wp.abs(offset) + wp.abs(shift)
    radius_sq = item.radius * item.radius
    value = wp.dot(point, point) - radius_sq
    error = _FLOAT_FILTER * (wp.dot(extent, extent) + radius_sq) + _UNDERFLOW_ERROR
    if value < -error:
        return 0
    if value > error:
        derivative = wp.dot(point, direction)
        derivative_error = _FLOAT_FILTER * wp.dot(extent, wp.abs(direction)) + _UNDERFLOW_ERROR
        if derivative > derivative_error:
            return 1
        if derivative < -derivative_error:
            return -1
    return _endpoint_wide(origin, direction, item, t)


@wp.func
def _discriminant_wide(origin: wp.vec2, direction: wp.vec2, item: DiscItem2,
                       filter_scale: wp.float64) -> wp.float64:
    dx, dy = wp.float64(direction[0]), wp.float64(direction[1])
    ox, oy = wp.float64(origin[0]), wp.float64(origin[1])
    cx, cy = wp.float64(item.center[0]), wp.float64(item.center[1])
    r = wp.float64(item.radius)
    rx, ry = r * dx, r * dy
    x, y = (ox - cx) * dy, (oy - cy) * dx
    cross = x - y
    radius_sq = rx * rx + ry * ry
    value = radius_sq - cross * cross
    extent = wp.abs(x) + wp.abs(y)
    magnitude = radius_sq + extent * extent
    if wp.abs(value) > filter_scale * magnitude or magnitude == wp.float64(0.0):
        return value
    zero = wp.float64(0.0)
    return quadratic_difference(wp.vec4d(rx, zero, zero, zero), wp.vec4d(ry, zero, zero, zero),
                                wp.vec4d(ox * dy, -cx * dy, -oy * dx, cy * dx), filter_scale)


@wp.func(inline=False)
def _line_misses(origin: wp.vec2, direction: wp.vec2, item: DiscItem2) -> bool:
    return _discriminant_wide(origin, direction, item, SIGN_FILTER) < wp.float64(0.0)


@wp.func(inline=False)
def _entry_linear(origin: wp.vec2, direction: wp.vec2, center: wp.vec2) -> wp.float64:
    zero = wp.float64(0.0)
    x = wp.vec4d(wp.float64(origin[0]), -wp.float64(center[0]), zero, zero)
    y = wp.vec4d(wp.float64(origin[1]), -wp.float64(center[1]), zero, zero)
    return linear_dot(x, y, wp.float64(direction[0]), wp.float64(direction[1]), MAGNITUDE_FILTER)


@wp.func(inline=False)
def _round_at_overflow(origin: wp.vec2, direction: wp.vec2, item: DiscItem2,
                       time: wp.float64) -> wp.float32:
    zero = wp.float64(0.0)
    negative = time < zero
    midpoint = wp.copysign(_TIME_MIDPOINT, time)
    dx, dy = wp.float64(direction[0]), wp.float64(direction[1])
    x, y = _endpoint_offsets(origin, item.center, dx, dy, midpoint)
    slope = linear_dot(x, y, dx, dy, SIGN_FILTER)
    excess = _endpoint_excess(x, y, item.radius)
    # On a line with a hit, a sample is strictly before entry if it is
    # outside and descending. It is strictly after entry if it is inside
    # or past the vertex. Equality at either signed midpoint overflows.
    if negative:
        if slope < zero and excess > zero:
            return -_MAX_TIME
        return -wp.inf
    if slope > zero or excess < zero:
        return _MAX_TIME
    return wp.inf


@wp.func
def _ray_entry(origin: wp.vec2, direction: wp.vec2, item: DiscItem2) -> wp.float32:
    zero = wp.float64(0.0)
    disc = _discriminant_wide(origin, direction, item, MAGNITUDE_FILTER)
    dx, dy = wp.float64(direction[0]), wp.float64(direction[1])
    x = wp.float64(origin[0]) - wp.float64(item.center[0])
    y = wp.float64(origin[1]) - wp.float64(item.center[1])
    a = dx * dx + dy * dy
    bx, by = x * dx, y * dy
    b = bx + by
    magnitude = wp.abs(bx) + wp.abs(by)
    if magnitude > zero and wp.abs(b) <= MAGNITUDE_FILTER * magnitude:
        b = _entry_linear(origin, direction, item.center)
    root = wp.sqrt(disc)
    if disc != zero and b < zero:
        r = wp.float64(item.radius)
        squared, radius_sq = x * x + y * y, r * r
        c = squared - radius_sq
        if wp.abs(c) <= MAGNITUDE_FILTER * (squared + radius_sq):
            c = exact_point_difference(origin, item.center, item.radius)
        time = c / (-b + root)
    else:
        time = (-b - root) / a
    # The relative root error is below 4e-9. Only estimates within the
    # midpoint margin can round to the wrong side of the overflow boundary.
    if wp.abs(wp.abs(time) - _TIME_MIDPOINT) <= _TIME_MIDPOINT_MARGIN:
        return _round_at_overflow(origin, direction, item, time)
    return wp.float32(time)


@warp_func
def _ray(ray: Ray, minimum: float, maximum: float, data: DiscsData2, slot: int,
         half_open: bool, store_times: bool) -> wp.vec2:
    item = _load(data, slot)
    origin = wp.vec2(ray.origin[0], ray.origin[1])
    direction = wp.vec2(ray.direction[0], ray.direction[1])
    offset = origin - item.center
    rx, ry = item.radius * direction[0], item.radius * direction[1]
    x, y = offset[0] * direction[1], offset[1] * direction[0]
    cross = x - y
    extent = wp.abs(x) + wp.abs(y)
    radius_sq = rx * rx + ry * ry
    disc = radius_sq - cross * cross
    # The four products feed the squares and therefore carry at most two
    # offset/product roundings. The sum, squares and subtraction increase
    # this to at most eight along any term. The absolute error floor also
    # covers gradual underflow. Infinite/NaN intermediates fail the filter.
    error = _FLOAT_FILTER * (radius_sq + extent * extent) + _UNDERFLOW_ERROR
    if disc < -error:
        return wp.vec2(0.0, 0.0)
    if not (disc > error) and _line_misses(origin, direction, item):
        return wp.vec2(0.0, 0.0)

    if wp.isfinite(minimum):
        start = _endpoint(origin, direction, item, offset, minimum)
        if start == 0:
            return wp.vec2(minimum, 1.0)
        if start > 0 or minimum == maximum:
            return wp.vec2(0.0, 0.0)
    if wp.isfinite(maximum):
        if _endpoint(origin, direction, item, offset, maximum) < 0:
            return wp.vec2(0.0, 0.0)

    if not store_times:
        return wp.vec2(0.0, 1.0)
    # Classify membership before rounding, then keep the time in the
    # caller's interval when rounding crosses an endpoint.
    entry = wp.min(wp.max(_ray_entry(origin, direction, item), minimum), maximum)
    if not wp.isfinite(entry):
        return wp.vec2(entry, -1.0)
    return wp.vec2(entry, 1.0)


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
    native = None
    euclidean = EuclideanOps(
        wp.vec2, _SCORE, as_warp_function(slot_evaluator(wp.vec2, DiscsData2, _load, _evaluate)),
        _evaluate, as_warp_function(point_finalizer(wp.vec2, DiscsData2, wp.vec2)), native=_SPACE.native,
    )
    ray = SingleRayOps(_ray)
    region = RegionIntersectionPolicy(_region)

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
