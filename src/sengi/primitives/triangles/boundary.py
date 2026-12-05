"""Indexed triangle boundary operations."""

import numpy as np
import warp as wp

from sengi.boundary.data import (
    CONE_VISIBILITY_HEADERS, BoundaryPreparationOps, BoundaryCore, BoundaryCoreData, ConePredicateFeatures, SilhouetteMeta, cone_visibility,
)
from sengi.boundary.indexed import (
    INDEXED_FEATURE_SCHEMA, Connectivity, EdgeFeatures, closed, feature_points,
    cyclic_edge_keys, indexed_core, indexed_core_packer, indexed_facets, indexed_measure_weights,
    indexed_normal, indexed_silhouette, specialize_indexed_surface,
)
from sengi.metrics.robin import FlatSurface, FlatSurfaceAssembly, RobinGeometryOps
from sengi.geometry.plane import facet_normals
from sengi.geometry.point_operations import SEGMENT_DISTANCE_HEADERS
from sengi.geometry.space import Space3
from sengi.primitives.triangles.types import TrianglesArrays3, TrianglesData3, TriangleItem3
from sengi.warp.contracts import CapabilityFamily, as_warp_function
from sengi.boundary.data import SilhouetteData
from sengi.bvh.device_tree import TreeData
from sengi.bvh.index import IndexSpec
from sengi.boundary.sampling import MeasureOps
from sengi.metrics.nearest import Silhouette
from sengi.boundary.classification import ClassificationOps
from sengi.util.headers import package_headers


def triangle_metadata(facets):
    """Measure indexed triangles in float64 before packing boundary metadata."""
    cross = facet_normals(np.asarray(facets, np.float32))
    lengths = np.linalg.norm(cross, axis=1)
    area = 0.5 * lengths
    normal = cross / np.where(lengths[:, None] > 0, lengths[:, None], 1.)
    return normal, area, lengths


def triangle_boundary_features(indices):
    """Undirected triangle edges, including repeated edges of degeneracies."""
    return np.sort(indices[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)


def prepare(data: TrianglesArrays3) -> BoundaryCoreData:
    normal, area, _ = triangle_metadata(indexed_facets(data, len(data.a), 3, 3))
    return indexed_core(data.vertices, data.indices, normal, area, triangle_boundary_features(np.asarray(data.indices)))


def silhouette(core: BoundaryCoreData, tree: TreeData, geometry: TrianglesArrays3) -> SilhouetteData:
    return indexed_silhouette(core, tree, cyclic_edge_keys)


def classification(arithmetic):
    Geometry = TrianglesData3

    @wp.func_native(f"return bvh::classify_triangle<{arithmetic.native_type}>(point, meta, slot);")
    def event(point: wp.vec3, geometry: Geometry, slot: int, original: int, meta: BoundaryCore) -> int: ...

    headers = package_headers("primitives/triangles", "triangle_classification.h",
                              dependencies=("primitives/triangles/native/triangle_crossing.h",
                                            "geometry/native/polygon_crossing.h", "geometry/native/ray_precision.h",
                                            "geometry/native/rays.h",
                                            "geometry/native/scalars.h"))
    return ClassificationOps(BoundaryCore, closed, event, native=headers.merged(arithmetic.native))


_MEASURE_HEADERS = package_headers(
    "primitives/triangles", "triangle_sample.h", dependencies=("boundary/native/sampling.h",),
)


def measure(arithmetic):
    @wp.func_native(f"bvh::sample_triangle<{arithmetic.native_type}>(item, uniforms, point, normal, pdf);")
    def sample_native(item: TriangleItem3, uniforms: wp.vec2, point: wp.ref[wp.vec3],
                      normal: wp.ref[wp.vec3], pdf: wp.ref[float]): ...

    @wp.func
    def sample(item: TriangleItem3, uniforms: wp.vec2):
        point = wp.vec3()
        normal = wp.vec3()
        pdf = float(0.0)
        sample_native(item, uniforms, point, normal, pdf)
        return point, normal, pdf

    return MeasureOps(as_warp_function(sample), indexed_measure_weights,
                      native=_MEASURE_HEADERS.merged(arithmetic.native))


_ROBIN_HEADERS = package_headers(
    "primitives/triangles", "triangle_robin.h",
    dependencies=("primitives/triangles/native/triangle_nearest.h", "primitives/triangles/native/triangle_distance.h",
                  "geometry/native/box_distance.h", "geometry/native/rounding.h",
                  "geometry/native/polygon.h"),
).merged(CONE_VISIBILITY_HEADERS, SEGMENT_DISTANCE_HEADERS)


def _specialize_surface(assembly: FlatSurfaceAssembly):
    return specialize_indexed_surface(assembly, geometry=TrianglesData3,
                                      policy="bvh::TriangleRobinGeometry")


@wp.func
def vertex(item: TriangleItem3, corner: int) -> wp.vec3:
    if corner == 0:
        return item.a
    if corner == 1:
        return item.b
    return item.c


_SPACE = Space3()
_CONNECTIVITY = Connectivity[TrianglesArrays3](
    lambda data: data.vertices, lambda data: data.indices, lambda data: data.vertices, lambda data: data.indices,
)
PREPARATION = BoundaryPreparationOps(prepare, indexed_core_packer(_CONNECTIVITY))
FEATURES = ConePredicateFeatures(silhouette, IndexSpec(EdgeFeatures(_SPACE)), INDEXED_FEATURE_SCHEMA,
                                native=CONE_VISIBILITY_HEADERS, visibility=as_warp_function(cone_visibility),
                                predicate=Silhouette())
CLASSIFY = CapabilityFamily(classification)
MEASURE = CapabilityFamily(measure)
def robin_geometry(load):
    return RobinGeometryOps(BoundaryCore, SilhouetteMeta, 3, load, as_warp_function(vertex),
                         as_warp_function(indexed_normal), FlatSurface(_specialize_surface, _ROBIN_HEADERS), INDEXED_FEATURE_SCHEMA,
                         as_warp_function(feature_points))
