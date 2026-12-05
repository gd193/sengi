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
from sengi.boundary.sampling import MeasureOps
from sengi.bvh.device_tree import TreeData
from sengi.bvh.index import IndexSpec
from sengi.geometry.plane import facet_normals
from sengi.geometry.space import Space3
from sengi.metrics.nearest import Silhouette
from sengi.metrics.robin import FlatSurface, FlatSurfaceAssembly, RobinGeometryOps
from sengi.primitives.planar_quads.types import PlanarQuadItem3, PlanarQuadsArrays3, PlanarQuadsData3
from sengi.warp.contracts import CapabilityFamily, as_warp_function
from sengi.util.precision import FP32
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


def _classification(arithmetic):
    @wp.func_native(f"return bvh::classify_planar_quad<{arithmetic.native_type}>(point, meta, slot);")
    def event(point: wp.vec3, geometry: PlanarQuadsData3, slot: int,
              original: int, meta: BoundaryCore) -> int: ...

    return ClassificationOps(BoundaryCore, closed, as_warp_function(event),
                             native=CROSSING_HEADERS.merged(arithmetic.native))


def _measure(arithmetic):
    @wp.func_native(f"bvh::sample_planar_quad<{arithmetic.native_type}>(item, uniforms, point, normal, pdf);")
    def sample_native(item: PlanarQuadItem3, uniforms: wp.vec2, point: wp.ref[wp.vec3],
                      normal: wp.ref[wp.vec3], pdf: wp.ref[float]): ...

    @wp.func
    def sample(item: PlanarQuadItem3, uniforms: wp.vec2):
        point = wp.vec3()
        normal = wp.vec3()
        pdf = float(0.0)
        sample_native(item, uniforms, point, normal, pdf)
        return point, normal, pdf

    return MeasureOps(as_warp_function(sample), indexed_measure_weights,
                      native=_MEASURE_HEADERS.merged(arithmetic.native))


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
                  "geometry/native/polygon_crossing.h", "geometry/native/ray_precision.h",
                  "geometry/native/rays.h",
                  "geometry/native/scalars.h"),
)
_MEASURE_HEADERS = package_headers(
    "primitives/planar_quads", "planar_quad_sample.h", dependencies=("boundary/native/sampling.h",),
)
_ROBIN_HEADERS = package_headers(
    "primitives/planar_quads", "planar_quad_robin.h",
    dependencies=("primitives/planar_quads/native/planar_quad_distance.h",
                  "primitives/planar_quads/native/planar_quad.h", "geometry/native/polygon.h",
                  "geometry/native/box_distance.h", "geometry/native/rounding.h",
                  "geometry/native/segment_distance.h"),
).merged(CONE_VISIBILITY_HEADERS, FP32.native)

_CONNECTIVITY = Connectivity[PlanarQuadsArrays3](
    lambda data: data.vertices, lambda data: data.indices, lambda data: data.vertices, lambda data: data.indices,
)
PREPARATION = BoundaryPreparationOps(prepare, indexed_core_packer(_CONNECTIVITY))
FEATURES = ConePredicateFeatures(silhouette, IndexSpec(EdgeFeatures(Space3())), INDEXED_FEATURE_SCHEMA,
                                 native=CONE_VISIBILITY_HEADERS, visibility=as_warp_function(cone_visibility),
                                 predicate=Silhouette())
CLASSIFY = CapabilityFamily(_classification)
MEASURE = CapabilityFamily(_measure)


def robin_geometry(load):
    return RobinGeometryOps(BoundaryCore, SilhouetteMeta, 4, as_warp_function(load),
                            as_warp_function(vertex), as_warp_function(indexed_normal), FlatSurface(_specialize_surface, _ROBIN_HEADERS),
                            INDEXED_FEATURE_SCHEMA, as_warp_function(feature_points))
