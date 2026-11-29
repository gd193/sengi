"""Triangle primitive specification and distance operations."""
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jax.typing import ArrayLike
from numpy.typing import NDArray

from sengi.geometry.packing import indexed_items, validate_finite
from sengi.primitives.triangles.crossings import native_triangle_crossing
from sengi.primitives.spec import IndexedBoundaryPrimitive
from sengi.primitives.triangles.triangle_frames import pack_triangle_frames
from sengi.primitives.triangles.types import TriangleItem3, TrianglesArrays3, TrianglesData3
from sengi.queries.domain import Ray
from sengi.warp.arrays import load_array
from sengi.warp.contracts import FusedNearestOps, as_warp_function
from sengi.warp.native import package_headers

if TYPE_CHECKING:
    from sengi.boundary.data import BoundaryCore, BoundaryCoreData, SilhouetteData, SilhouetteMeta
    from sengi.primitives.silhouette_edges.types import SilhouetteItem3


@wp.func
def _separated(axis: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
               center: wp.vec3d, half: wp.vec3d) -> bool:
    p0 = wp.dot(axis, a - center)
    p1 = wp.dot(axis, b - center)
    p2 = wp.dot(axis, c - center)
    radius = wp.dot(wp.abs(axis), half)
    return wp.min(p0, wp.min(p1, p2)) > radius or wp.max(p0, wp.max(p1, p2)) < -radius


@wp.func
def _edge_separated(edge: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                    center: wp.vec3d, half: wp.vec3d) -> bool:
    return (_separated(wp.cross(edge, wp.vec3d(1.0, 0.0, 0.0)), a, b, c, center, half) or
            _separated(wp.cross(edge, wp.vec3d(0.0, 1.0, 0.0)), a, b, c, center, half) or
            _separated(wp.cross(edge, wp.vec3d(0.0, 0.0, 1.0)), a, b, c, center, half))


@wp.func
def triangle3_intersects(data: TrianglesData3, slot: int, lo: wp.vec3, hi: wp.vec3) -> bool:
    # Packed indices retain the input vertices; float32 edges may not reconstruct
    # them when a triangle spans very different coordinate magnitudes.
    indices = load_array(data.indices, slot)
    a = wp.vec3d(load_array(data.vertices, indices[0]))
    b = wp.vec3d(load_array(data.vertices, indices[1]))
    c = wp.vec3d(load_array(data.vertices, indices[2]))
    # The box axes test the three coordinate ranges, including flat boxes.
    for axis in range(3):
        if wp.min(a[axis], wp.min(b[axis], c[axis])) > hi[axis] or wp.max(a[axis], wp.max(b[axis], c[axis])) < lo[axis]:
            return False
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
    value.a = load_array(data.a, index)
    value.e1 = load_array(data.e1, index)
    value.e2 = load_array(data.e2, index)
    value.b = load_array(data.b, index)
    value.c = load_array(data.c, index)
    return value


@wp.func
def bounds_of_item(item: TriangleItem3) -> tuple[wp.vec3, wp.vec3]:
    return (wp.min(item.a, wp.min(item.b, item.c)),
            wp.max(item.a, wp.max(item.b, item.c)))


_NATIVE = package_headers(
    "primitives/triangles", "triangle_nearest.h", "triangle_crossing.h",
    dependencies=("primitives/triangles/native/triangle_distance.h", "geometry/native/determinant.h",
                  "geometry/native/box_distance.h", "geometry/native/rounding.h"),
)


def _triangle_data(vertices: ArrayLike, indices: ArrayLike) -> TrianglesArrays3:
    items, connectivity = indexed_items(vertices, indices, 3, 3)
    a, b, c = items[:, 0], items[:, 1], items[:, 2]
    e1, e2 = b - a, c - a
    validate_finite((a, e1, e2))
    source_vertices = jnp.asarray(vertices, dtype=jnp.float32)
    connectivity = connectivity.astype(np.int32)
    frame = pack_triangle_frames(items)
    return TrianglesArrays3(jnp.asarray(a), jnp.asarray(e1), jnp.asarray(e2), source_vertices,
                            jnp.asarray(connectivity), jnp.asarray(b), jnp.asarray(c), jnp.asarray(frame))


def _triangle_bounds(data: TrianglesArrays3) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    facets = np.asarray(data.vertices)[np.asarray(data.indices)]
    return facets.min(axis=1), facets.max(axis=1)


def _triangle_pack(data: TrianglesArrays3, ids: NDArray[np.integer[Any]] | jax.Array) -> TrianglesArrays3:
    return type(data)(data.a[ids], data.e1[ids], data.e2[ids], data.vertices, data.indices[ids],
                      data.b[ids], data.c[ids], data.frame[ids])


@lru_cache(maxsize=None)
def Triangles() -> "IndexedBoundaryPrimitive[TrianglesArrays3, TrianglesData3, TriangleItem3, wp.vec3, BoundaryCoreData, BoundaryCore, SilhouetteData, SilhouetteMeta, SilhouetteItem3]":
    from sengi.primitives.triangles.boundary import boundary_adapter as triangle_boundary_adapter

    dimension = 3
    Vec, Data, Item = wp.vec3, TrianglesData3, TriangleItem3
    from sengi.queries.region import RegionIntersectionPolicy

    item_bounds = as_warp_function(bounds_of_item)
    host_bounds, host_pack = _triangle_bounds, _triangle_pack

    @wp.func_native("return bvh::triangle_score(query, data, slot);")
    def score_at(query: Vec, data: Data, slot: int) -> wp.float64: ...

    @wp.func_native("return bvh::triangle_closest(query, data, slot);")
    def closest_at(query: Vec, data: Data, slot: int) -> Vec: ...

    @wp.func_native("return bvh::closest_triangle(query, item.a, item.b, item.c);")
    def closest(query: Vec, item: Item) -> Vec: ...

    @wp.func_native("return bvh::triangle_nearest_at(query, data, slot, limit);")
    def nearest_at(query: Vec, data: Data, slot: int, limit: float) -> wp.vec4: ...

    @wp.func_native("return bvh::triangle_nearest_candidate(query, item.a, item.b, item.c, limit);")
    def nearest_item(query: Vec, item: Item, limit: float) -> wp.vec4: ...

    @wp.func
    def candidate_at(query: Vec, data: Data, slot: int, limit: float):
        evaluated = nearest_at(query, data, slot, limit)
        return wp.vec3(evaluated[0], evaluated[1], evaluated[2]), evaluated[3]

    @wp.func
    def candidate_item(query: Vec, item: Item, limit: float):
        evaluated = nearest_item(query, item, limit)
        return wp.vec3(evaluated[0], evaluated[1], evaluated[2]), evaluated[3]

    @wp.func_native("return bvh::conservative_box_score<true>(query, lower, upper);")
    def nearest_bound(query: Vec, lower: wp.vec3, upper: wp.vec3) -> float: ...

    fused = FusedNearestOps(as_warp_function(candidate_at),
                            as_warp_function(candidate_item),
                            as_warp_function(nearest_bound))

    def bind_fused_euclidean(primitive):
        # The slot evaluator reads the original triangle layout directly.
        # Copied descriptors may supply a different geometry operation.
        if (primitive.dimension == dimension and primitive.point_type is Vec
                and primitive.data_type is Data and primitive.item_type is Item
                and primitive.load is load and primitive.bounds_of_item is item_bounds
                and primitive.closest_euclidean is closest
                and primitive.score_euclidean_at is score_at
                and primitive.closest_euclidean_at is closest_at
                and primitive.host_bounds is host_bounds
                and primitive.host_pack is host_pack):
            return fused
        return None

    @wp.func
    def intersect(ray: Ray, minimum: float, maximum: float,
                  data: Data, slot: int, half_open: bool, store_times: bool):
        return native_triangle_crossing(ray, minimum, maximum, data.a[slot],
                                        data.b[slot], data.c[slot], half_open, store_times)

    return IndexedBoundaryPrimitive(
        dimension=dimension, point_type=Vec, data_type=Data, item_type=Item,
        region_policy=RegionIntersectionPolicy(as_warp_function(triangle3_intersects)),
        load=as_warp_function(load), bounds_of_item=item_bounds, host_bounds=host_bounds, host_pack=host_pack,
        closest_euclidean=as_warp_function(closest),
        score_euclidean_at=as_warp_function(score_at),
        closest_euclidean_at=as_warp_function(closest_at),
        intersect=as_warp_function(intersect),
        group_leaves=True, cache_nearest_bounds=False, name="triangles",
        prepare_indexed=_triangle_data,
        boundary_adapter=triangle_boundary_adapter(), bind_fused_euclidean=bind_fused_euclidean, native=_NATIVE,
    )
