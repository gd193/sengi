"""Each implicit capability rejects a provider with the required attribute absent."""
from sengi.util.precision import Arithmetic, FP32
from typing import Protocol

from sengi import bvh
from sengi.boundary.data import (
    BoundaryCore, BoundaryCoreData, ConePredicateFeatures, FeaturePredicate, PredicateFeatures,
    SilhouetteData, SilhouetteFeatureOps, SilhouetteMeta,
)
from sengi.boundary.indexed import INDEXED_CONE, EdgeFeatures, SilhouetteFeature, VertexFeatures
from sengi.boundary.prepare import prepare_boundary
from sengi.geometry.space import Space3
from sengi.metrics.nearest import Angular, Euclidean, Metric, PredicateContext, Silhouette
from sengi.metrics.robin import FlatSurface, PlanarCurve, RobinGeometryOps, bind_euclidean_robin, bind_robin_metric
from sengi.primitives.points import Points3
from sengi.primitives.segments import Segments2
from sengi.primitives.segments.types import SegmentItem2, SegmentsArrays2, SegmentsData2
from sengi.primitives.triangles import Triangles3
from sengi.queries import boundary_sample, classification, knn, nearest, radius, rays, region, robin_radius, silhouette, star_radius
from sengi.queries.domain import RayIteratorPrimitive
from sengi.primitives.triangles.types import TriangleItem3, TrianglesArrays3, TrianglesData3
from sengi.warp.contracts import DevicePrimitiveSpec
from tests.typing.warp_api.real_extension import ExternalArrays, ExternalPoints
import warp as wp


def missing(source: ExternalArrays) -> None:
    primitive = ExternalPoints()
    spec = bvh.IndexSpec(primitive)
    Euclidean().bind(primitive, FP32)  # expect: reportArgumentType
    Angular().bind(primitive, FP32)  # expect: reportArgumentType
    Silhouette().bind(primitive, PredicateContext(wp.vec3), FP32)  # expect: reportArgumentType
    rays.bind(spec)  # expect: reportCallIssue # expect: reportArgumentType
    region.bind(spec)  # expect: reportCallIssue # expect: reportArgumentType
    classification.bind(spec)  # expect: reportArgumentType # expect: reportCallIssue
    boundary_sample.bind(spec)  # expect: reportArgumentType # expect: reportCallIssue
    silhouette.bind(spec)  # expect: reportArgumentType # expect: reportCallIssue
    robin_radius.bind(bvh.IndexSpec(Points3()))  # expect: reportArgumentType # expect: reportCallIssue
    prepare_boundary(bvh.build(primitive, source), source, silhouettes=False)  # expect: reportCallIssue # expect: reportArgumentType


def iterator_required(primitive: RayIteratorPrimitive[TrianglesArrays3, TrianglesData3, TriangleItem3, wp.vec3, int]) -> None:
    rays.bind(bvh.IndexSpec(primitive), "all")


iterator_required(Triangles3())  # expect: reportArgumentType


def invalid_overrides() -> None:
    segment = bvh.IndexSpec(Segments2())
    robin_radius.bind(segment, metric=Angular())  # expect: reportCallIssue # expect: reportArgumentType
    robin_radius.bind(segment, None, Angular())  # expect: reportCallIssue # expect: reportArgumentType
    nearest.bind(bvh.IndexSpec(Triangles3()), Angular())  # expect: reportCallIssue # expect: reportArgumentType
    nearest.bind(bvh.IndexSpec(Points3()), predicate=Silhouette())  # expect: reportCallIssue # expect: reportArgumentType
    Euclidean.with_ops(None)  # expect: reportArgumentType
    Angular.with_endpoints(None)  # expect: reportArgumentType
    Silhouette.with_adjacent_normals(None)  # expect: reportArgumentType
    Euclidean.with_robin_geometry(None)  # expect: reportArgumentType
    silhouette.bind(bvh.IndexSpec(Triangles3()), predicate=Angular())  # expect: reportCallIssue # expect: reportArgumentType
    boundary_sample.bind(segment, None, boundary_sample.bind(bvh.IndexSpec(Triangles3())).region)  # expect: reportCallIssue # expect: reportArgumentType
    robin_radius.bind(segment, Euclidean().bind_robin(Triangles3(), FP32))  # expect: reportCallIssue # expect: reportArgumentType


class WrongRobinMetric:
    native = None

    def bind_robin(self, primitive: DevicePrimitiveSpec[SegmentsData2, SegmentItem2, wp.vec2], arithmetic: Arithmetic):
        return Euclidean().bind_robin(Triangles3(), arithmetic)


def incompatible_robin_result() -> None:
    spec = bvh.IndexSpec(Segments2())
    robin_radius.bind(spec, metric=WrongRobinMetric())  # expect: reportCallIssue # expect: reportArgumentType
    robin_radius.bind(spec, None, WrongRobinMetric())  # expect: reportCallIssue # expect: reportArgumentType
    robin_radius.bind(spec, metric=WrongRobinMetric(), core_host_type=BoundaryCoreData, feature_host_type=SilhouetteData)  # expect: reportCallIssue # expect: reportArgumentType


def invalid_robin_nearest_ops() -> None:
    primitive = Segments2()
    bind_euclidean_robin(primitive, object(), primitive.robin_geometry, FP32)  # expect: reportArgumentType
    bind_euclidean_robin(primitive, Euclidean().bind(Triangles3(), FP32), primitive.robin_geometry, FP32)  # expect: reportArgumentType


class WrongMetric:
    native = None

    def bind(self, primitive: Segments2, arithmetic: Arithmetic):
        return Euclidean().bind(Triangles3(), arithmetic)


def incompatible_metric_results() -> None:
    spec = bvh.IndexSpec(Segments2())
    nearest.bind(spec, WrongMetric())  # expect: reportCallIssue # expect: reportArgumentType
    knn.bind(spec, 2, WrongMetric())  # expect: reportCallIssue # expect: reportArgumentType
    radius.bind(spec, WrongMetric())  # expect: reportCallIssue # expect: reportArgumentType


def incompatible_planar_model() -> None:
    geometry = Triangles3().robin_geometry
    RobinGeometryOps(geometry.core_type, geometry.feature_type, geometry.vertex_count, geometry.load_face,  # expect: reportCallIssue
                     geometry.vertex, geometry.normal,
                     PlanarCurve(INDEXED_CONE), geometry.references, geometry.feature_points)  # expect: reportArgumentType


def flat_surface_requires_3d(model: FlatSurface[wp.vec2, SegmentsData2, BoundaryCore, SilhouetteMeta]) -> None:
    geometry = Segments2().robin_geometry
    RobinGeometryOps(geometry.core_type, geometry.feature_type, 3, geometry.load_face,  # expect: reportCallIssue
                     geometry.vertex, geometry.normal,
                     model, geometry.references, geometry.feature_points)  # expect: reportArgumentType


class WrongFeatureProvider(DevicePrimitiveSpec[SegmentsData2, SegmentItem2, wp.vec2], Protocol):
    @property
    def silhouette_features(self) -> SilhouetteFeatureOps[
        SegmentsArrays2, BoundaryCoreData, SilhouetteData, SilhouetteMeta, SilhouetteFeature, wp.vec3, EdgeFeatures
    ]: ...


def incompatible_silhouette_features(primitive: WrongFeatureProvider, source: SegmentsArrays2) -> None:
    segments = Segments2()
    features = segments.silhouette_features
    SilhouetteFeatureOps(features.build, bvh.IndexSpec(Triangles3()), features.schema)  # expect: reportArgumentType
    wrong = SilhouetteFeatureOps(features.build, bvh.IndexSpec(EdgeFeatures(Space3())), features.schema)
    silhouette.bind(bvh.IndexSpec(segments), features=wrong)  # expect: reportCallIssue # expect: reportArgumentType
    silhouette.bind(bvh.IndexSpec(primitive))  # expect: reportCallIssue # expect: reportArgumentType
    index = bvh.build(segments, source)
    prepare_boundary(index, source, features=wrong)  # expect: reportCallIssue # expect: reportArgumentType
    prepare_boundary(index, source, preparation=segments.boundary_preparation, features=wrong)  # expect: reportCallIssue # expect: reportArgumentType


segment_features = Segments2().silhouette_features


class LookalikeFeatures:
    build = segment_features.build
    feature_spec = segment_features.feature_spec
    schema = segment_features.schema
    native = segment_features.native


class LookalikeFeatureProvider(DevicePrimitiveSpec[SegmentsData2, SegmentItem2, wp.vec2], Protocol):
    @property
    def silhouette_features(self) -> LookalikeFeatures: ...


def feature_capability_requires_a_record(primitive: LookalikeFeatureProvider, source: SegmentsArrays2) -> None:
    index = bvh.build(Segments2(), source)
    features = LookalikeFeatures()
    silhouette.bind(index.spec, features=features)  # expect: reportCallIssue # expect: reportArgumentType
    star_radius.bind(index.spec, features=features)  # expect: reportCallIssue # expect: reportArgumentType
    prepare_boundary(index, source, features=features)  # expect: reportCallIssue # expect: reportArgumentType
    silhouette.bind(bvh.IndexSpec(primitive))  # expect: reportCallIssue # expect: reportArgumentType


def feature_predicate_must_accept_the_leaf_item(predicate: FeaturePredicate[VertexFeatures, SegmentItem2]) -> None:
    features = Segments2().silhouette_features
    PredicateFeatures(features.build, features.feature_spec, features.schema, predicate=predicate)  # expect: reportArgumentType
    ConePredicateFeatures(features.build, features.feature_spec, features.schema,
                          visibility=features.visibility, predicate=predicate)  # expect: reportArgumentType



def metric_must_finalize_to_primitive_point(
    metric: Metric[Segments2, wp.vec2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec3],
) -> None:
    spec = bvh.IndexSpec(Segments2())
    nearest.bind(spec, metric)  # expect: reportCallIssue # expect: reportArgumentType
    knn.bind(spec, 2, metric)  # expect: reportCallIssue # expect: reportArgumentType
    radius.bind(spec, metric)  # expect: reportCallIssue # expect: reportArgumentType


def invalid_robin_arithmetic() -> None:
    bind_robin_metric(Triangles3(), Euclidean())  # expect: reportCallIssue
    bind_robin_metric(Triangles3(), Euclidean(), "cfp32")  # expect: reportArgumentType
