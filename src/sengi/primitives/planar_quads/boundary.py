"""Indexed planar-quad boundary capabilities."""
import numpy as np
import warp as wp

from sengi.boundary.classification import ClassificationOps
from sengi.boundary.data import (
    CONE_VISIBILITY_HEADERS, BoundaryCore, BoundaryCoreData, BoundaryPreparationOps,
    ConePredicateFeatures, SilhouetteData, SilhouetteMeta, cone_visibility,
)
from sengi.boundary.indexed import (
    INDEXED_FEATURE_SCHEMA, Connectivity, EdgeFeatures, closed, cyclic_edge_keys, feature_points,
    indexed_core, indexed_core_packer, indexed_facets, indexed_measure_weights, indexed_normal,
    indexed_silhouette, specialize_indexed_surface,
)
from sengi.boundary.sampling import MeasureOps, sample_triangle_coordinates
from sengi.bvh.device_tree import TreeData
from sengi.bvh.index import IndexSpec
from sengi.geometry.plane import facet_normals
from sengi.geometry.space import Space3
from sengi.metrics.nearest import Silhouette
from sengi.metrics.robin import FlatSurface, FlatSurfaceAssembly, RobinGeometryOps
from sengi.primitives.planar_quads.types import PlanarQuadItem3, PlanarQuadsArrays3, PlanarQuadsData3
from sengi.warp.contracts import as_warp_function
from sengi.util.headers import package_headers


def prepare(data: PlanarQuadsArrays3) -> BoundaryCoreData:
    facets = indexed_facets(data, len(data.a), 3, 4)
    first = facet_normals(facets[:, (0, 1, 2)])
    second = facet_normals(facets[:, (0, 2, 3)])
    twice_area = np.linalg.norm(first, axis=1) + np.linalg.norm(second, axis=1)
    edges = np.sort(np.stack((data.indices, np.roll(data.indices, -1, axis=1)), axis=-1).reshape(-1, 2),
                    axis=1)
    return indexed_core(data.vertices, data.indices, (first + second) / twice_area[:, None],
                        0.5 * twice_area, edges)


def silhouette(core: BoundaryCoreData, tree: TreeData, geometry: PlanarQuadsArrays3) -> SilhouetteData:
    return indexed_silhouette(core, tree, cyclic_edge_keys)


@wp.func_native("return bvh::classify_planar_quad(point, meta, slot);")
def event(point: wp.vec3, geometry: PlanarQuadsData3, slot: int, original: int, meta: BoundaryCore) -> int: ...


@wp.func_native("return bvh::planar_quad_area_vector(a, b, c);")
def area_vector(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3d: ...


@wp.func
def sample(item: PlanarQuadItem3, uniforms: wp.vec2):
    a, b, c, d = wp.vec3d(item.a), wp.vec3d(item.b), wp.vec3d(item.c), wp.vec3d(item.d)
    first = area_vector(item.a, item.b, item.c)
    second = area_vector(item.a, item.c, item.d)
    area1, area2 = wp.length(first), wp.length(second)
    twice_area = area1 + area2
    u = wp.float64(uniforms[0]) * twice_area
    v = wp.float64(uniforms[1])
    point = wp.vec3d()
    if u < area1:
        point = sample_triangle_coordinates(a, b, c, u / area1, v)
    else:
        point = sample_triangle_coordinates(a, c, d, wp.clamp((u - area1) / area2,
                                                              wp.float64(0.0), wp.float64(1.0)), v)
    return wp.vec3(point), wp.vec3((first + second) / twice_area), wp.float32(wp.float64(2.0) / twice_area)


@wp.func
def vertex(item: PlanarQuadItem3, corner: int) -> wp.vec3:
    if corner == 0:
        return item.a
    if corner == 1:
        return item.b
    if corner == 2:
        return item.c
    return item.d


def _specialize_surface(assembly: FlatSurfaceAssembly):
    return specialize_indexed_surface(assembly, geometry=PlanarQuadsData3,
                                      policy="bvh::PlanarQuadRobinGeometry")


CROSSING_HEADERS = package_headers(
    "primitives/planar_quads", "planar_quad_crossing.h",
    dependencies=("primitives/planar_quads/native/planar_quad.h",
                  "geometry/native/filtered_determinant.h", "geometry/native/determinant.h"),
)
_MEASURE_HEADERS = package_headers(
    "primitives/planar_quads", "planar_quad_sample.h",
    dependencies=("primitives/planar_quads/native/planar_quad.h",
                  "geometry/native/filtered_determinant.h",
                  "geometry/native/determinant.h"),
)
_ROBIN_HEADERS = package_headers(
    "primitives/planar_quads", "planar_quad_robin.h",
    dependencies=("primitives/planar_quads/native/planar_quad_distance.h",
                  "primitives/planar_quads/native/planar_quad.h", "geometry/native/plane_height.h",
                  "geometry/native/filtered_determinant.h", "geometry/native/determinant.h",
                  "geometry/native/box_distance.h", "geometry/native/rounding.h",
                  "geometry/native/segment_distance.h"),
).merged(CONE_VISIBILITY_HEADERS)

_CONNECTIVITY = Connectivity[PlanarQuadsArrays3](
    lambda data: data.vertices, lambda data: data.indices, lambda data: data.vertices, lambda data: data.indices,
)
PREPARATION = BoundaryPreparationOps(prepare, indexed_core_packer(_CONNECTIVITY))
FEATURES = ConePredicateFeatures(silhouette, IndexSpec(EdgeFeatures(Space3())), INDEXED_FEATURE_SCHEMA,
                                 native=CONE_VISIBILITY_HEADERS, visibility=as_warp_function(cone_visibility),
                                 predicate=Silhouette())
CLASSIFY = ClassificationOps(BoundaryCore, closed, as_warp_function(event), native=CROSSING_HEADERS)
MEASURE = MeasureOps(as_warp_function(sample), indexed_measure_weights, native=_MEASURE_HEADERS)


def robin_geometry(load):
    return RobinGeometryOps(BoundaryCore, SilhouetteMeta, 4, as_warp_function(load),
                            as_warp_function(vertex), as_warp_function(indexed_normal), FlatSurface(_specialize_surface, _ROBIN_HEADERS),
                            INDEXED_FEATURE_SCHEMA, as_warp_function(feature_points))
