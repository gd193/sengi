"""Convex planar quadrilaterals with indexed 3D corners."""
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray

from sengi.geometry.boxes import box_contains_point
from sengi.geometry.packing import array_bounds, indexed_items, validate_finite
from sengi.geometry.space import Space3
from sengi.metrics.nearest import EuclideanOps, point_finalizer
from sengi.primitives.planar_quads import boundary
from sengi.primitives.planar_quads.types import PlanarQuadItem3, PlanarQuadsArrays3, PlanarQuadsData3
from sengi.primitives.planar_quads.validation import validate_faces
from sengi.queries.domain import SingleRayOps
from sengi.queries.region import RegionIntersectionPolicy
from sengi.warp.arrays import array_reader
from sengi.warp.contracts import CapabilityFamily, Ray, TraversalHints, as_warp_function
from sengi.util.headers import package_headers


_read_point = array_reader(wp.vec3)


@wp.func
def load(data: PlanarQuadsData3, slot: int) -> PlanarQuadItem3:
    item = PlanarQuadItem3()
    item.a = _read_point(data.a, slot)
    item.b = _read_point(data.b, slot)
    item.c = _read_point(data.c, slot)
    item.d = _read_point(data.d, slot)
    return item


@wp.func
def bounds_of_item(item: PlanarQuadItem3) -> tuple[wp.vec3, wp.vec3]:
    return (wp.min(wp.min(item.a, item.b), wp.min(item.c, item.d)),
            wp.max(wp.max(item.a, item.b), wp.max(item.c, item.d)))


def _euclidean(arithmetic):
    policy = arithmetic.native_type

    @wp.func_native(f"return bvh::planar_quad_candidate<{policy}>(query, {{item.a, item.b, item.c, item.d}}, limit);")
    def nearest_item(query: wp.vec3, item: PlanarQuadItem3, limit: float) -> wp.vec4: ...

    @wp.func_native(f"return bvh::planar_quad_candidate<{policy}>(query, bvh::load_planar_quad(data, slot), limit);")
    def nearest_at(query: wp.vec3, data: PlanarQuadsData3, slot: int, limit: float) -> wp.vec4: ...

    @wp.func
    def candidate_at(query: wp.vec3, data: PlanarQuadsData3, slot: int, limit: float):
        value = nearest_at(query, data, slot, limit)
        return wp.vec3(value[0], value[1], value[2]), value[3]

    @wp.func
    def candidate_item(query: wp.vec3, item: PlanarQuadItem3, limit: float):
        value = nearest_item(query, item, limit)
        return wp.vec3(value[0], value[1], value[2]), value[3]

    return EuclideanOps(wp.vec3, _SPACE.conservative_box_score, as_warp_function(candidate_at),
                        as_warp_function(candidate_item), point_finalizer(wp.vec3, PlanarQuadsData3, wp.vec3),
                        native=_DISTANCE_HEADERS.merged(arithmetic.native))


def _ray(arithmetic):
    @wp.func_native(f"""
        return bvh::planar_quad_crossing<{arithmetic.native_type}>(
            ray, bvh::load_planar_quad(data, slot), lo, hi, half_open, store_times);
    """)
    def intersect(ray: Ray, lo: float, hi: float, data: PlanarQuadsData3, slot: int,
                  half_open: bool, store_times: bool) -> wp.vec2: ...

    return SingleRayOps(as_warp_function(intersect), native=boundary.CROSSING_HEADERS.merged(arithmetic.native))


def _region(arithmetic):
    @wp.func_native(f"""
        return bvh::planar_quad_intersects<{arithmetic.native_type}>(
            {{item.a, item.b, item.c, item.d}}, lo, hi);
    """)
    def test(item: PlanarQuadItem3, lo: wp.vec3, hi: wp.vec3) -> bool: ...

    @wp.func
    def intersects(data: PlanarQuadsData3, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
        item = load(data, slot)
        return (box_contains_point(item.a, lo, hi) or box_contains_point(item.b, lo, hi)
                or box_contains_point(item.c, lo, hi) or box_contains_point(item.d, lo, hi)
                or test(item, lo, hi))

    return RegionIntersectionPolicy(as_warp_function(intersects), native=_REGION_HEADERS.merged(arithmetic.native))


_DISTANCE_HEADERS = package_headers(
    "primitives/planar_quads", "planar_quad_distance.h",
    dependencies=("primitives/planar_quads/native/planar_quad.h",
                  "geometry/native/polygon.h",
                  "geometry/native/box_distance.h", "geometry/native/rounding.h",
                  "geometry/native/segment_distance.h"),
)
_REGION_HEADERS = package_headers(
    "primitives/planar_quads", "planar_quad_region.h",
    dependencies=("primitives/planar_quads/native/planar_quad.h",
                  "geometry/native/polygon.h", "geometry/native/segment_distance.h"),
)
_SPACE = Space3()


@dataclass(frozen=True)
class PlanarQuads3:
    """Four strictly convex cyclic corners in a common plane."""

    space = _SPACE
    data_type = PlanarQuadsData3
    item_type = PlanarQuadItem3
    load = as_warp_function(load)
    bounds_of_item = as_warp_function(bounds_of_item)
    euclidean = CapabilityFamily(_euclidean)
    ray = CapabilityFamily(_ray)
    region = CapabilityFamily(_region)
    boundary_preparation = boundary.PREPARATION
    silhouette_features = boundary.FEATURES
    classification = boundary.CLASSIFY
    measure = boundary.MEASURE
    robin_geometry = boundary.robin_geometry(load)
    traversal_hints = TraversalHints(True, frozenset(("knn",)))
    native = None

    def indexed(self, vertices: ArrayLike, faces: ArrayLike) -> PlanarQuadsArrays3:
        items, connectivity = indexed_items(vertices, faces, 3, 4)
        source_vertices = jnp.asarray(vertices, dtype=jnp.float32)
        validate_finite((source_vertices,))
        validate_faces(items)
        return PlanarQuadsArrays3(jnp.asarray(items[:, 0]), jnp.asarray(items[:, 1]),
                                 jnp.asarray(items[:, 2]), jnp.asarray(items[:, 3]),
                                 source_vertices, jnp.asarray(connectivity, dtype=jnp.int32))

    def bounds(self, data: PlanarQuadsArrays3) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        return array_bounds(data.a, data.b, data.c, data.d)

    def pack(self, data: PlanarQuadsArrays3,
             ids: NDArray[np.integer[Any]] | jax.Array) -> PlanarQuadsArrays3:
        return PlanarQuadsArrays3(data.a[ids], data.b[ids], data.c[ids], data.d[ids],
                                 data.vertices, data.indices[ids])
