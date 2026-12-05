"""Triangle primitive specification and distance operations."""
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray

from sengi.geometry.boxes import box_contains_point
from sengi.geometry.point_operations import SEGMENT_DISTANCE_HEADERS
from sengi.geometry.space import Space3
from sengi.geometry.packing import indexed_items, validate_finite
from sengi.primitives.triangles import boundary
from sengi.queries.domain import SingleRayOps
from sengi.queries.region import RegionIntersectionPolicy
from sengi.metrics.nearest import EuclideanOps, point_finalizer
from sengi.primitives.triangles.types import TriangleItem3, TrianglesArrays3, TrianglesData3
from sengi.warp.arrays import array_reader
from sengi.warp.contracts import CapabilityFamily, TraversalHints, Ray, as_warp_function
from sengi.util.headers import package_headers

_read_point = array_reader(wp.vec3)


@wp.func
def load(data: TrianglesData3, index: int) -> TriangleItem3:
    value = TriangleItem3()
    value.a = _read_point(data.a, index)
    value.e1 = _read_point(data.e1, index)
    value.e2 = _read_point(data.e2, index)
    value.b = _read_point(data.b, index)
    value.c = _read_point(data.c, index)
    return value


@wp.func
def bounds_of_item(item: TriangleItem3) -> tuple[wp.vec3, wp.vec3]:
    return (wp.min(item.a, wp.min(item.b, item.c)),
            wp.max(item.a, wp.max(item.b, item.c)))


_REGION_HEADERS = package_headers(
    "primitives/triangles", "triangle_region.h",
    dependencies=("geometry/native/polygon.h",),
).merged(SEGMENT_DISTANCE_HEADERS)
_DISTANCE_HEADERS = package_headers(
    "primitives/triangles", "triangle_nearest.h",
    dependencies=("primitives/triangles/native/triangle_distance.h", "geometry/native/polygon.h",
                  "geometry/native/box_distance.h",
                  "geometry/native/rounding.h"),
).merged(SEGMENT_DISTANCE_HEADERS)
_RAY_HEADERS = package_headers(
    "primitives/triangles", "triangle_crossing.h",
    dependencies=("geometry/native/polygon_crossing.h", "geometry/native/ray_precision.h", "geometry/native/rays.h",
                  "geometry/native/scalars.h"),
)
_SPACE = Space3()


def _region(arithmetic):
    @wp.func_native(f"return bvh::triangle_intersects<{arithmetic.native_type}>(a, b, c, lo, hi);")
    def test(a: wp.vec3, b: wp.vec3, c: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> bool: ...

    @wp.func
    def intersects(data: TrianglesData3, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
        a = data.a[slot]
        if box_contains_point(a, lo, hi):
            return True
        b = data.b[slot]
        if box_contains_point(b, lo, hi):
            return True
        c = data.c[slot]
        return box_contains_point(c, lo, hi) or test(a, b, c, lo, hi)

    return RegionIntersectionPolicy(as_warp_function(intersects), native=_REGION_HEADERS)


def _euclidean(arithmetic):
    policy = arithmetic.native_type

    @wp.func_native(f"return bvh::triangle_nearest_at<{policy}>(query, data, slot, limit);")
    def nearest_at(query: wp.vec3, data: TrianglesData3, slot: int, limit: float) -> wp.vec4: ...

    @wp.func_native(f"return bvh::triangle_nearest_candidate<{policy}>(query, item.a, item.b, item.c, limit);")
    def nearest_item(query: wp.vec3, item: TriangleItem3, limit: float) -> wp.vec4: ...

    @wp.func
    def candidate_at(query: wp.vec3, data: TrianglesData3, slot: int, limit: float):
        evaluated = nearest_at(query, data, slot, limit)
        return wp.vec3(evaluated[0], evaluated[1], evaluated[2]), evaluated[3]

    @wp.func
    def candidate_item(query: wp.vec3, item: TriangleItem3, limit: float):
        evaluated = nearest_item(query, item, limit)
        return wp.vec3(evaluated[0], evaluated[1], evaluated[2]), evaluated[3]

    return EuclideanOps(wp.vec3, _SPACE.conservative_box_score, as_warp_function(candidate_at),
                        as_warp_function(candidate_item), point_finalizer(wp.vec3, TrianglesData3, wp.vec3),
                        native=_DISTANCE_HEADERS)


def _ray(arithmetic):
    @wp.func_native(f"""
        return bvh::triangle_crossing<{arithmetic.native_type}>(
            ray, minimum, maximum, data.a[slot], data.b[slot], data.c[slot], half_open, store_times);
    """)
    def intersect(ray: Ray, minimum: float, maximum: float, data: TrianglesData3,
                  slot: int, half_open: bool, store_times: bool) -> wp.vec2: ...

    return SingleRayOps(as_warp_function(intersect), native=_RAY_HEADERS.merged(arithmetic.native))


@dataclass(frozen=True)
class Triangles3:
    """Indexed 3D triangles."""

    space = _SPACE
    data_type = TrianglesData3
    item_type = TriangleItem3
    load = as_warp_function(load)
    bounds_of_item = as_warp_function(bounds_of_item)
    euclidean = CapabilityFamily(_euclidean)
    ray = CapabilityFamily(_ray)
    region = CapabilityFamily(_region)
    traversal_hints = TraversalHints(True, frozenset(("knn",)))
    native = None
    boundary_preparation = boundary.PREPARATION
    silhouette_features = boundary.FEATURES
    classification = boundary.CLASSIFY
    measure = boundary.MEASURE
    robin_geometry = boundary.robin_geometry(load)

    def indexed(self, vertices: ArrayLike, faces: ArrayLike) -> TrianglesArrays3:
        items, connectivity = indexed_items(vertices, faces, 3, 3)
        a, b, c = items[:, 0], items[:, 1], items[:, 2]
        e1, e2 = b - a, c - a
        validate_finite((a, e1, e2))
        source_vertices = jnp.asarray(vertices, dtype=jnp.float32)
        connectivity = connectivity.astype(np.int32)
        return TrianglesArrays3(jnp.asarray(a), jnp.asarray(e1), jnp.asarray(e2), source_vertices,
                               jnp.asarray(connectivity), jnp.asarray(b), jnp.asarray(c))

    def bounds(self, data: TrianglesArrays3) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        facets = np.asarray(data.vertices)[np.asarray(data.indices)]
        return facets.min(axis=1), facets.max(axis=1)

    def pack(self, data: TrianglesArrays3,
             ids: NDArray[np.integer[Any]] | jax.Array) -> TrianglesArrays3:
        return TrianglesArrays3(data.a[ids], data.e1[ids], data.e2[ids], data.vertices, data.indices[ids],
                               data.b[ids], data.c[ids])
