"""Indexed segment boundary operations."""

import numpy as np
import warp as wp

from sengi.boundary.data import (
    CONE_VISIBILITY_HEADERS, BoundaryPreparationOps, BoundaryCore, BoundaryCoreData, ConePredicateFeatures, SilhouetteMeta, cone_visibility,
)
from sengi.boundary.indexed import (
    INDEXED_CONE, INDEXED_FEATURE_SCHEMA, Connectivity, VertexFeatures, closed, feature_points,
    indexed_core, indexed_core_packer, indexed_facets, indexed_measure_weights, indexed_silhouette,
)
from sengi.metrics.robin import PlanarCurve, RobinGeometryOps
from sengi.geometry.space import Space2
from sengi.primitives.segments.types import SegmentsArrays2, SegmentsData2, SegmentItem2
from sengi.warp.arrays import array_reader
from sengi.warp.contracts import CapabilityFamily, as_warp_function
from sengi.boundary.data import SilhouetteData
from sengi.bvh.device_tree import TreeData
from sengi.bvh.index import IndexSpec
from sengi.boundary.sampling import MeasureOps
from sengi.metrics.nearest import Silhouette
from sengi.boundary.classification import ClassificationOps
from sengi.util.headers import package_headers


_read_normal = array_reader(wp.vec3)


def prepare(data: SegmentsArrays2) -> BoundaryCoreData:
    facets = indexed_facets(data, len(data.a), 2, 2).astype(np.float64)
    edge = facets[:, 1] - facets[:, 0]
    cross = np.column_stack((edge[:, 1], -edge[:, 0]))
    length = np.linalg.norm(cross, axis=1)
    normal = cross / np.where(length[:, None] > 0, length[:, None], 1.)
    return indexed_core(_SPACE.embed_points_np(np.asarray(data.vertices)), data.indices,
                        np.pad(normal, ((0, 0), (0, 1))), length, np.asarray(data.indices).reshape(-1, 1))


def vertex_keys(face):
    return ((v,) for v in face)


def silhouette(core: BoundaryCoreData, tree: TreeData, geometry: SegmentsArrays2) -> SilhouetteData:
    return indexed_silhouette(core, tree, vertex_keys)


def classification(arithmetic):
    Geometry = SegmentsData2

    @wp.func_native(f"return bvh::classify_segment<{arithmetic.native_type}>(point, meta, slot);")
    def event(point: wp.vec2, geometry: Geometry, slot: int, original: int, meta: BoundaryCore) -> int: ...

    headers = package_headers("primitives/segments", "segment_classification.h")
    return ClassificationOps(BoundaryCore, closed, event, native=headers.merged(arithmetic.native))


def measure(arithmetic):
    @wp.func_native(f"bvh::sample_segment<{arithmetic.native_type}>(item, uniforms, point, normal, pdf);")
    def sample_native(item: SegmentItem2, uniforms: wp.vec2, point: wp.ref[wp.vec2],
                      normal: wp.ref[wp.vec2], pdf: wp.ref[float]): ...

    @wp.func
    def sample(item: SegmentItem2, uniforms: wp.vec2):
        point = wp.vec2()
        normal = wp.vec2()
        pdf = float(0.0)
        sample_native(item, uniforms, point, normal, pdf)
        return point, normal, pdf

    headers = package_headers("primitives/segments", "segment_sample.h")
    return MeasureOps(as_warp_function(sample), indexed_measure_weights, native=headers.merged(arithmetic.native))


@wp.func
def vertex(item: SegmentItem2, corner: int) -> wp.vec2:
    if corner == 0:
        return item.a
    return item.b


@wp.func
def normal(core: BoundaryCore, slot: int) -> wp.vec2:
    value = _read_normal(core.primitive_normal, slot)
    return wp.vec2(value[0], value[1])


_SPACE = Space2()
_CONNECTIVITY = Connectivity[SegmentsArrays2](
    lambda data: data.vertices, lambda data: data.indices, lambda data: data.vertices, lambda data: data.indices,
)
PREPARATION = BoundaryPreparationOps(prepare, indexed_core_packer(_CONNECTIVITY))
FEATURES = ConePredicateFeatures(silhouette, IndexSpec(VertexFeatures(_SPACE)), INDEXED_FEATURE_SCHEMA,
                                native=CONE_VISIBILITY_HEADERS, visibility=as_warp_function(cone_visibility),
                                predicate=Silhouette())
CLASSIFY = CapabilityFamily(classification)
MEASURE = CapabilityFamily(measure)
def robin_geometry(load):
    return RobinGeometryOps(BoundaryCore, SilhouetteMeta, 2, load, as_warp_function(vertex),
                         as_warp_function(normal), PlanarCurve(INDEXED_CONE), INDEXED_FEATURE_SCHEMA,
                         as_warp_function(feature_points))
