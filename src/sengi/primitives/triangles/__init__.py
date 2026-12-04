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
from sengi.geometry.space import Space3
from sengi.geometry.packing import indexed_items, validate_finite
from sengi.primitives.triangles.crossings import native_triangle_crossing
from sengi.primitives.triangles import boundary
from sengi.queries.domain import SingleRayOps
from sengi.queries.region import RegionIntersectionPolicy
from sengi.metrics.nearest import EuclideanOps, point_finalizer
from sengi.primitives.triangles.types import TriangleItem3, TrianglesArrays3, TrianglesData3
from sengi.warp.arrays import array_reader
from sengi.warp.contracts import TraversalHints, Ray, as_warp_function
from sengi.util.headers import package_headers

@wp.func
def _separated(axis: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
               center: wp.vec3d, half: wp.vec3d) -> bool:
    p0 = wp.dot(axis, a - center)
    p1 = wp.dot(axis, b - center)
    p2 = wp.dot(axis, c - center)
    radius = wp.dot(wp.abs(axis), half)
    return wp.min(p0, wp.min(p1, p2)) > radius or wp.max(p0, wp.max(p1, p2)) < -radius


_read_point = array_reader(wp.vec3)


@wp.func
def _edge_separated(edge: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                    center: wp.vec3d, half: wp.vec3d) -> bool:
    return (_separated(wp.cross(edge, wp.vec3d(1.0, 0.0, 0.0)), a, b, c, center, half) or
            _separated(wp.cross(edge, wp.vec3d(0.0, 1.0, 0.0)), a, b, c, center, half) or
            _separated(wp.cross(edge, wp.vec3d(0.0, 0.0, 1.0)), a, b, c, center, half))


@wp.func_native("return bvh::triangle_region_filter({a, b, c}, lo, hi);")
def _region_filter(a: wp.vec3, b: wp.vec3, c: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> int: ...


@wp.func
def triangle3_intersects(data: TrianglesData3, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
    # Each packed corner is an exact witness, including for a degenerate triangle.
    # Load later corners only if the earlier ones leave the result undecided.
    pa = data.a[slot]
    if box_contains_point(pa, lo, hi):
        return True
    pb = data.b[slot]
    if box_contains_point(pb, lo, hi):
        return True
    pc = data.c[slot]
    if box_contains_point(pc, lo, hi):
        return True
    # These comparisons select and order exact float32 values, including for
    # flat boxes. Widen only when the coordinate intervals overlap.
    for axis in range(3):
        if (wp.min(pa[axis], wp.min(pb[axis], pc[axis])) > hi[axis]
                or wp.max(pa[axis], wp.max(pb[axis], pc[axis])) < lo[axis]):
            return False
    decision = _region_filter(pa, pb, pc, lo, hi)
    if decision >= 0:
        return decision == 1
    a, b, c = wp.vec3d(pa), wp.vec3d(pb), wp.vec3d(pc)
    center = wp.vec3d(lo) * wp.float64(0.5) + wp.vec3d(hi) * wp.float64(0.5)
    half = wp.vec3d(hi) * wp.float64(0.5) - wp.vec3d(lo) * wp.float64(0.5)
    if _edge_separated(b - a, a, b, c, center, half):
        return False
    if _edge_separated(c - b, a, b, c, center, half):
        return False
    if _edge_separated(a - c, a, b, c, center, half):
        return False
    return not _separated(wp.cross(b - a, c - a), a, b, c, center, half)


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


_REGION_HEADERS = package_headers("primitives/triangles", "triangle_region.h")

_NATIVE = package_headers(
    "primitives/triangles", "triangle_nearest.h", "triangle_crossing.h",
    dependencies=("primitives/triangles/native/triangle_distance.h", "geometry/native/determinant.h",
                  "geometry/native/box_distance.h", "geometry/native/rounding.h",
                  "geometry/native/rays.h", "geometry/native/scalars.h"),
)


@wp.func_native("return bvh::triangle_nearest_at(query, data, slot, limit);")
def nearest_at(query: wp.vec3, data: TrianglesData3, slot: int, limit: float) -> wp.vec4: ...

@wp.func_native("return bvh::triangle_nearest_candidate(query, item.a, item.b, item.c, limit);")
def nearest_item(query: wp.vec3, item: TriangleItem3, limit: float) -> wp.vec4: ...

@wp.func
def candidate_at(query: wp.vec3, data: TrianglesData3, slot: int, limit: float):
    evaluated = nearest_at(query, data, slot, limit)
    return wp.vec3(evaluated[0], evaluated[1], evaluated[2]), evaluated[3]

@wp.func
def candidate_item(query: wp.vec3, item: TriangleItem3, limit: float):
    evaluated = nearest_item(query, item, limit)
    return wp.vec3(evaluated[0], evaluated[1], evaluated[2]), evaluated[3]

@wp.func
def intersect(ray: Ray, minimum: float, maximum: float,
              data: TrianglesData3, slot: int, half_open: bool, store_times: bool):
    return native_triangle_crossing(ray, minimum, maximum, data.a[slot],
                                    data.b[slot], data.c[slot], half_open, store_times)



_SPACE = Space3()


@dataclass(frozen=True)
class Triangles3:
    """Indexed 3D triangles."""

    space = _SPACE
    data_type = TrianglesData3
    item_type = TriangleItem3
    load = as_warp_function(load)
    bounds_of_item = as_warp_function(bounds_of_item)
    euclidean = EuclideanOps(wp.vec3, space.conservative_box_score, as_warp_function(candidate_at),
                             as_warp_function(candidate_item), point_finalizer(wp.vec3, TrianglesData3, wp.vec3),
                             native=_NATIVE)
    ray = SingleRayOps(as_warp_function(intersect), native=_NATIVE)
    region = RegionIntersectionPolicy(as_warp_function(triangle3_intersects), native=_REGION_HEADERS)
    traversal_hints = TraversalHints(True, frozenset(("knn",)))
    native = _NATIVE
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
