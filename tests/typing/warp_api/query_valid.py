"""All query families retain concrete third-party callback and payload types."""
from sengi.util.precision import Arithmetic, FP32
from dataclasses import dataclass
from typing import Any, assert_type

from sengi.bvh.device_tree import TreeData
from sengi.bvh.index import DeviceIndexSpec
from sengi import bvh
from sengi.boundary.prepare import prepare_boundary
import warp as wp
from sengi.boundary.classification import ClassificationOps
from sengi.queries.domain import RayIteratorOps, SingleRayOps
from sengi.boundary.sampling import MeasureOps, SamplingData
from sengi.queries.boundary_sample import RegionOps
from sengi.queries.boundary_sample import bind as bind_boundary_sample
from sengi.queries.classification import bind as bind_classification
from sengi.queries.overlap import bind as bind_overlap
from sengi.queries.rays import bind as bind_rays
from tests.typing.warp_api.real_extension import ExternalArrays, ExternalData, ExternalItem, ExternalPoints
from tests.typing.warp_api.query_extension import (
    Cursor, ExternalMetadata, ExternalRobinMetric, MetadataArrays, classification_event, cone_features, intersect, metadata_valid,
    next_hit, region_contains, region_overlaps, region_valid, sample,
)
from sengi.boundary.data import BoundaryCore, BoundaryData, PredicateFeatures, SilhouetteFeatureOps, SilhouetteMeta
from sengi.boundary.indexed import INDEXED_CONE, SilhouetteFeature, VertexFeatures
from sengi.queries import knn, nearest, radius, silhouette
from sengi.queries.results import IdPoint, IdPointResult, ResultPolicy
from sengi.warp.contracts import PointPair, WarpFunction
from sengi.warp.sort import morton_order
from sengi.jax.ffi import QueryOrder
from sengi.metrics.robin import PlanarCurve, RobinGeometryDevicePrimitive, RobinGeometryOps, RobinOps
from sengi.queries.robin_radius import RobinQuery, bind as bind_robin_radius
from tests.typing.warp_api.query_extension import make_robin_ops
import jax
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.queries.star_radius import bind as bind_star_radius
from sengi.metrics.nearest import Angular, Euclidean, EuclideanRobinPrimitive, Metric, NearestCallbacks, Predicate, PredicateContext, Silhouette
from tests.typing.warp_api.query_extension import external_features, external_preparation, FeatureArrays
from tests.typing.warp_api.real_extension import external_bound, external_evaluate
from sengi.primitives.points import Points3
from sengi.primitives.points.types import PointsData3
from sengi.primitives.segments import Segments2
from sengi.primitives.segments.types import SegmentItem2, SegmentsArrays2, SegmentsData2
from sengi.primitives.triangles import Triangles3
from sengi.primitives.triangles.types import TriangleItem3
from tests.typing.warp_api.query_extension import builtin_intersect
from sengi.boundary.data import BoundaryCoreData, SilhouetteData
from sengi.boundary.robin import RobinData

single: SingleRayOps[ExternalData] = SingleRayOps(intersect=intersect)
multiple: RayIteratorOps[ExternalData, Cursor] = RayIteratorOps(state_type=Cursor, next_hit=next_hit)
classification: ClassificationOps[wp.vec3, ExternalData, ExternalMetadata] = ClassificationOps(
    ExternalMetadata, metadata_valid, classification_event)
measure: MeasureOps[ExternalItem, wp.vec3, ExternalArrays] = MeasureOps(sample, lambda core: core.positions[:, 0])
region: RegionOps[float, wp.vec3] = RegionOps(float, (), region_valid, region_overlaps, region_contains)
primitive = ExternalPoints()


assert_type(Triangles3().measure.specialize(FP32), MeasureOps[TriangleItem3, wp.vec3, BoundaryCoreData])
ray = bind_rays(bvh.IndexSpec(primitive), ops=single)
stateful_ray = bind_rays(bvh.IndexSpec(primitive), "all", ops=multiple)
classify = bind_classification(bvh.IndexSpec(primitive), classification, metadata_host_type=MetadataArrays)
sampler = bind_boundary_sample(bvh.IndexSpec(primitive), measure, region)
overlap = bind_overlap(bvh.IndexSpec(primitive))

robin: RobinOps[wp.vec3, ExternalData, ExternalItem, BoundaryCore, SilhouetteMeta] = make_robin_ops()
robin_query = bind_robin_radius(bvh.IndexSpec(primitive), robin)
robin_from_metric = bind_robin_radius(bvh.IndexSpec(primitive), metric=ExternalRobinMetric())


def invoke(tree: TreeData, geometry: ExternalArrays, arrays: jax.Array,
           sampling: SamplingData[ExternalArrays], metadata: MetadataArrays) -> None:
    classify(BoundaryData(bvh.IndexData(tree, geometry), metadata, None), arrays)
    order = assert_type(morton_order(primitive.space, arrays), QueryOrder)
    ray(bvh.IndexData(tree, geometry), arrays, arrays, order=order)
    stateful_ray(bvh.IndexData(tree, geometry), arrays, arrays, max_hits=4)
    sampler(sampling, arrays, 1.0, arrays, order=order)
    overlap(bvh.IndexData(tree, geometry), arrays, arrays)

silhouette_query = bind_silhouette(bvh.IndexSpec(primitive), NearestCallbacks(external_evaluate, external_bound), features=external_features)
star_query = bind_star_radius(bvh.IndexSpec(primitive), features=external_features)

def invoke_features(tree: TreeData, geometry: ExternalArrays, core: BoundaryCoreData,
                    features: FeatureArrays, arrays: jax.Array) -> None:
    silhouette_query(BoundaryData(bvh.IndexData(tree, geometry), core, features), arrays)
    star_query(BoundaryData(bvh.IndexData(tree, geometry), core, features), arrays, 10.0)

builtin_ray_ops: SingleRayOps[PointsData3] = SingleRayOps(intersect=builtin_intersect)
builtin_ray = bind_rays(bvh.IndexSpec(Points3()), ops=builtin_ray_ops)


def invoke_robin(metadata: RobinData[ExternalArrays, BoundaryCoreData, SilhouetteData],
                 arrays: jax.Array) -> None:
    robin_query(metadata, arrays)
    robin_from_metric(metadata, arrays)


def construct_boundary(geometry: ExternalArrays) -> tuple[BoundaryCoreData, FeatureArrays | None]:
    index = bvh.build(primitive, geometry)
    assert_type(index, bvh.Index[ExternalPoints, ExternalArrays])
    assert_type(index.spec.primitive, ExternalPoints)
    boundary = prepare_boundary(index, geometry, preparation=external_preparation, features=external_features)
    return boundary.core, boundary.silhouette


class GeometryRobinMetric:
    native = None

    def bind_robin(
        self, primitive: RobinGeometryDevicePrimitive[SegmentsData2, SegmentItem2, wp.vec2, BoundaryCore, SilhouetteMeta], arithmetic: Arithmetic,
    ) -> RobinOps[wp.vec2, SegmentsData2, SegmentItem2, BoundaryCore, SilhouetteMeta]:
        return Euclidean().bind_robin(Segments2(), arithmetic)


class EuclideanGeometryRobinMetric:
    native = None

    def bind_robin(
        self, primitive: EuclideanRobinPrimitive[SegmentsData2, SegmentItem2, wp.vec2, wp.vec2, BoundaryCore, SilhouetteMeta], arithmetic: Arithmetic,
    ) -> RobinOps[wp.vec2, SegmentsData2, SegmentItem2, BoundaryCore, SilhouetteMeta]:
        return Euclidean().bind_robin(primitive, arithmetic)


class SegmentRobinMetric:
    native = None

    def bind_robin(self, primitive: Segments2, arithmetic: Arithmetic) -> RobinOps[wp.vec2, SegmentsData2, SegmentItem2, BoundaryCore, SilhouetteMeta]:
        return Euclidean().bind_robin(primitive, arithmetic)


segment_spec = bvh.IndexSpec(Segments2())
segment_robin = bind_robin_radius(segment_spec, metric=SegmentRobinMetric())
assert_type(segment_robin.ops, RobinOps[wp.vec2, SegmentsData2, SegmentItem2, BoundaryCore, SilhouetteMeta])
bind_robin_radius(segment_spec, metric=GeometryRobinMetric())
bind_robin_radius(segment_spec, None, EuclideanGeometryRobinMetric(),
                  core_host_type=BoundaryCoreData, feature_host_type=SilhouetteData)
assert_type(
    bind_robin_radius(segment_spec, core_host_type=MetadataArrays, feature_host_type=FeatureArrays),
    RobinQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, MetadataArrays, BoundaryCore, FeatureArrays, SilhouetteMeta],
)

assert_type(
    bind_robin_radius(segment_spec, core_host_type=MetadataArrays),
    RobinQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, MetadataArrays, BoundaryCore, SilhouetteData, SilhouetteMeta],
)
assert_type(
    bind_robin_radius(segment_spec, feature_host_type=FeatureArrays),
    RobinQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, BoundaryCoreData, BoundaryCore, FeatureArrays, SilhouetteMeta],
)
assert_type(
    bind_robin_radius(segment_spec, metric=SegmentRobinMetric(), feature_host_type=FeatureArrays),
    RobinQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, BoundaryCoreData, BoundaryCore, FeatureArrays, SilhouetteMeta],
)


def concrete_callback_metric_and_predicate(
    evaluate: WarpFunction[[wp.vec2, SegmentItem2], tuple[wp.vec2, float]],
    lower_bound: WarpFunction[[wp.vec2, wp.vec3, wp.vec3], float],
    predicate: Predicate[Segments2, wp.vec2, SegmentItem2],
    device_spec: DeviceIndexSpec[Segments2, SegmentsData2, SegmentItem2, wp.vec2],
) -> None:
    assert_type(nearest.bind(segment_spec, evaluate=evaluate, lower_bound=lower_bound, predicate=predicate),
                nearest.NearestQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])
    assert_type(knn.bind(segment_spec, 2, evaluate=evaluate, lower_bound=lower_bound, predicate=predicate),
                knn.KnnQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])
    assert_type(radius.bind(segment_spec, evaluate=evaluate, lower_bound=lower_bound, predicate=predicate),
                radius.RadiusQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])
    nearest.bind(device_spec, evaluate=evaluate, lower_bound=lower_bound, predicate=predicate)
    knn.bind(device_spec, 2, evaluate=evaluate, lower_bound=lower_bound, predicate=predicate)
    radius.bind(device_spec, evaluate=evaluate, lower_bound=lower_bound, predicate=predicate)


def concrete_score_metric_and_predicate(
    metric: Metric[Segments2, wp.vec2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2],
    predicate: Predicate[Segments2, wp.vec2, SegmentItem2],
) -> None:
    assert_type(nearest.bind(segment_spec, metric, predicate=predicate),
                nearest.NearestQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])
    assert_type(knn.bind(segment_spec, 2, metric, predicate=predicate),
                knn.KnnQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])
    assert_type(radius.bind(segment_spec, metric, predicate=predicate),
                radius.RadiusQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])
    assert_type(nearest.bind(segment_spec, predicate=predicate),
                nearest.NearestQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])
    assert_type(knn.bind(segment_spec, 2, predicate=predicate),
                knn.KnnQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])
    assert_type(radius.bind(segment_spec, predicate=predicate),
                radius.RadiusQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, wp.vec2])


def concrete_angular_predicate(
    predicate: Predicate[Segments2, PointPair, SegmentItem2],
    device_spec: DeviceIndexSpec[Segments2, SegmentsData2, SegmentItem2, wp.vec2],
    selected: ResultPolicy[PointPair, SegmentItem2, wp.vec2, wp.vec3],
    accumulator: radius.RadiusAccumulator[PointPair, SegmentItem2, wp.vec2, int, wp.vec3],
) -> None:
    metric = Angular()
    assert_type(nearest.bind(segment_spec, metric, predicate=predicate),
                nearest.NearestQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, PointPair])
    assert_type(knn.bind(segment_spec, 2, metric, predicate=predicate),
                knn.KnnQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, PointPair])
    assert_type(radius.bind(segment_spec, metric, predicate=predicate),
                radius.RadiusQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, PointPair])
    assert_type(nearest.bind(device_spec, metric, predicate=predicate),
                nearest.NearestQuery[Any, SegmentsData2, SegmentItem2, wp.vec2, PointPair])
    assert_type(knn.bind(device_spec, 2, metric, predicate=predicate),
                knn.KnnQuery[Any, SegmentsData2, SegmentItem2, wp.vec2, PointPair])
    assert_type(radius.bind(device_spec, metric, predicate=predicate),
                radius.RadiusQuery[Any, SegmentsData2, SegmentItem2, wp.vec2, PointPair])
    assert_type(nearest.bind(segment_spec, metric, predicate=predicate, result_policy=selected),
                nearest.SelectedNearestQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, PointPair, wp.vec3])
    assert_type(nearest.bind(device_spec, metric, predicate=predicate, result_policy=selected),
                nearest.SelectedNearestQuery[Any, SegmentsData2, SegmentItem2, wp.vec2, PointPair, wp.vec3])
    assert_type(nearest.bind(segment_spec, metric, predicate=predicate, result_policy=IdPoint()),
                nearest.SelectedNearestQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, PointPair, IdPointResult[wp.vec2]])
    assert_type(nearest.bind(device_spec, metric, predicate=predicate, result_policy=IdPoint()),
                nearest.SelectedNearestQuery[Any, SegmentsData2, SegmentItem2, wp.vec2, PointPair, IdPointResult[wp.vec2]])
    assert_type(knn.bind(segment_spec, 2, metric, predicate=predicate, result_policy=selected),
                knn.SelectedKnnQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, PointPair, wp.vec3])
    assert_type(knn.bind(device_spec, 2, metric, predicate=predicate, result_policy=selected),
                knn.SelectedKnnQuery[Any, SegmentsData2, SegmentItem2, wp.vec2, PointPair, wp.vec3])
    assert_type(knn.bind(segment_spec, 2, metric, predicate=predicate, result_policy=IdPoint()),
                knn.SelectedKnnQuery[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, PointPair, IdPointResult[wp.vec2]])
    assert_type(knn.bind(device_spec, 2, metric, predicate=predicate, result_policy=IdPoint()),
                knn.SelectedKnnQuery[Any, SegmentsData2, SegmentItem2, wp.vec2, PointPair, IdPointResult[wp.vec2]])
    assert_type(radius.bind(segment_spec, metric, predicate=predicate, mode="accumulate", accumulator=accumulator),
                radius.RadiusReduction[SegmentsArrays2, SegmentsData2, SegmentItem2, wp.vec2, PointPair, wp.vec3])
    assert_type(radius.bind(device_spec, metric, predicate=predicate, mode="accumulate", accumulator=accumulator),
                radius.RadiusReduction[Any, SegmentsData2, SegmentItem2, wp.vec2, PointPair, wp.vec3])


class VertexPredicate:
    native = None

    def bind(self, primitive: VertexFeatures, context: PredicateContext[wp.vec2], arithmetic: Arithmetic
             ) -> WarpFunction[[wp.vec2, SilhouetteFeature], bool]:
        return Silhouette().bind(primitive, context, arithmetic)


silhouette.bind(segment_spec, predicate=VertexPredicate())
silhouette.bind(segment_spec, Euclidean(), predicate=VertexPredicate())
silhouette.bind(segment_spec, features=Segments2().silhouette_features, predicate=VertexPredicate())
silhouette.bind(segment_spec, Euclidean(), features=Segments2().silhouette_features, predicate=VertexPredicate())


declared_features = Segments2().silhouette_features
unfiltered_features = SilhouetteFeatureOps(declared_features.build, declared_features.feature_spec, declared_features.schema)
predicate_features = PredicateFeatures(declared_features.build, declared_features.feature_spec, declared_features.schema,
                                       predicate=declared_features.predicate)
silhouette.bind(segment_spec, features=unfiltered_features)
silhouette.bind(segment_spec, features=cone_features)
bind_star_radius(segment_spec, features=predicate_features)


@dataclass(frozen=True)
class TriangleSubclass(Triangles3):
    pass


@dataclass(frozen=True)
class SegmentSubclass(Segments2):
    pass


bind_rays(bvh.IndexSpec(TriangleSubclass()))
silhouette.bind(bvh.IndexSpec(SegmentSubclass()))


planar = Segments2().robin_geometry
assert_type(
    RobinGeometryOps(planar.core_type, planar.feature_type, planar.vertex_count, planar.load_face,
                     planar.vertex, PlanarCurve(INDEXED_CONE), planar.references, planar.feature_points),
    RobinGeometryOps[SegmentsData2, SegmentItem2, wp.vec2, BoundaryCore, SilhouetteMeta],
)
