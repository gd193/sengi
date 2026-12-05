"""Device calls keep query, geometry, metadata and buffer types."""
from sengi.util.precision import CFP32, FP32
from sengi import bvh
from typing import Any, Callable, assert_type

import jax
import numpy as np
from numpy.typing import NDArray
import warp as wp
from sengi.warp.contracts import DeviceArray, DeviceArray2D, DevicePrimitiveSpec, PointPair, validate_warp_callbacks
from sengi.warp.device import configure_query_kernel
from sengi.bvh.device_tree import DeviceTree, IndexSchema, TreeData, pack_built_tree
from sengi.bvh.tree import BVHPayload, validate_tree
from sengi.jax.ffi import flatten_vector_queries
from sengi.metrics.nearest import Angular, Euclidean, EuclideanRobinPrimitive, Silhouette
from sengi.primitives.points import Points2, Points3
from sengi.primitives.points.types import PointsData2, PointsData3
from sengi.primitives.triangles.types import TriangleItem3, TrianglesArrays3, TrianglesData3
from sengi.primitives.triangles import Triangles3
from sengi.boundary.data import BoundaryCore, BoundaryCoreData, SilhouetteData, SilhouetteMeta
from sengi.boundary.indexed import EdgeFeatures, VertexFeatures
from sengi.geometry.space import Space2, Space3
from sengi.primitives.silhouette_edges import SilhouetteEdges3
from sengi.primitives.silhouette_edges.types import SilhouetteEdgesArrays3, SilhouetteEdgesData3, SilhouetteItem3
from sengi.queries import radius, region_classify
from sengi.queries.region import RegionDevicePrimitive
from sengi.boundary.sampling import SamplingMeta
from sengi.metrics.robin import CoefficientMeta, RobinOps, bind_robin_metric
from sengi.queries.nearest import NearestQuery, bind as bind_nearest
from sengi.queries.knn import KnnQuery, bind as bind_knn
from sengi.queries.rays import bind as bind_rays
from sengi.queries.rays import validate_all_hit_outputs
from sengi.queries.classification import bind as bind_classification
from sengi.queries.boundary_sample import BoundarySampleQuery, bind as bind_boundary_sample
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.queries.star_radius import bind as bind_star_radius
from sengi.queries.robin_radius import RobinQuery, bind as bind_robin_radius


def directly_bind_robin_metric() -> None:
    assert_type(bind_robin_metric(Triangles3(), Euclidean(), CFP32),
                RobinOps[wp.vec3, TrianglesData3, TriangleItem3, BoundaryCore, SilhouetteMeta])



def point_queries(tree: DeviceTree, geometry: PointsData3, point: wp.vec3,
                  values: DeviceArray2D[float], ids: DeviceArray2D[int],
                  points: DeviceArray2D[wp.vec3]) -> None:
    nearest = bind_nearest(bvh.IndexSpec(Points3()), Euclidean())
    assert_type(nearest.kernel, wp.Kernel)
    assert_type(nearest.device(point, 10., tree, geometry), tuple[wp.vec3, float, int, int])
    knn = bind_knn(bvh.IndexSpec(Points3()), 4, Euclidean())
    assert_type(knn.check_batch, Callable[[int], None] | None)
    assert_type(knn.device(point, 10., tree, geometry, values, ids, 0), tuple[int, int])
    knn_points = bind_knn(bvh.IndexSpec(Points3()), 4, Euclidean(), return_points=True)
    assert_type(knn_points.device(point, 10., tree, geometry, values, points, 0), tuple[int, int])



def planar_point_queries(tree: DeviceTree, geometry: PointsData2, point: wp.vec2) -> None:
    primitive = Points2()
    assert_type(primitive.space, Space2)
    nearest = bind_nearest(bvh.IndexSpec(primitive), Euclidean())
    assert_type(nearest.device(point, 10., tree, geometry), tuple[wp.vec2, float, int, int])

def boundaries(tree: DeviceTree, geometry: TrianglesData3, point: wp.vec3,
               core: BoundaryCore, feature: SilhouetteMeta, sampling: SamplingMeta, coefficients: CoefficientMeta,
               times: DeviceArray[float], ids: DeviceArray[int], counts: DeviceArray[int], statuses: DeviceArray[int],
               all_times: DeviceArray2D[float], all_ids: DeviceArray2D[int]) -> None:
    validate_all_hit_outputs(all_times, all_ids, counts, statuses, device="cuda:0")
    first = bind_rays(bvh.IndexSpec(Triangles3()), 'first')
    validate_warp_callbacks(first.device, None)
    first.device(point, point, 0., 10., -1, tree, geometry, times, ids, counts, statuses, 0)
    bind_rays(bvh.IndexSpec(Triangles3()), 'any').device(point, point, 0., 10., -1, tree, geometry, counts, statuses, 0)
    bind_rays(bvh.IndexSpec(Triangles3()), 'count').device(point, point, 0., 10., -1, tree, geometry, counts, statuses, 0)
    bind_rays(bvh.IndexSpec(Triangles3()), 'all').device(point, point, 0., 10., -1, tree, geometry, all_times, all_ids, counts, statuses, 0)
    assert_type(bind_classification(bvh.IndexSpec(Triangles3())).device(point, tree, geometry, core), tuple[float, int])
    assert_type(bind_silhouette(bvh.IndexSpec(Triangles3())).device(point, 10., tree, feature), tuple[wp.vec3, float, int, int])
    assert_type(bind_star_radius(bvh.IndexSpec(Triangles3())).device(point, 10., tree, feature), tuple[float, int])
    assert_type(bind_robin_radius(bvh.IndexSpec(Triangles3())).device(point, 10., tree, geometry, core, feature, coefficients), tuple[float, int])
    assert_type(bind_boundary_sample(bvh.IndexSpec(Triangles3())).device(point, 10., point, tree, geometry, sampling), tuple[wp.vec3, wp.vec3, float, int, int])


def configure(kernel: wp.Kernel) -> None:
    spec = bvh.IndexSpec(Triangles3())
    silhouette = bind_silhouette(spec)
    star = bind_star_radius(spec)
    assert_type(silhouette.build_options, wp.ModuleBuildOptions)
    assert_type(star.build_options, wp.ModuleBuildOptions)
    configure_query_kernel(kernel, silhouette, star)


def host_payload(tree: TreeData, queries: jax.Array) -> None:
    tree.validate_array_layout()
    assert_type(tree.schema, IndexSchema)
    assert_type(tree.schema.spec, bvh.IndexSpec[Any])
    assert_type(validate_tree(tree, 2), tuple[dict[str, NDArray[np.int32]], list[int]])
    assert_type(flatten_vector_queries(queries, 3), tuple[jax.Array, tuple[int, ...]])


def host_triangle_payload(data: TrianglesArrays3, payload: BVHPayload, lo: NDArray[np.float32],
                          hi: NDArray[np.float32], queries: jax.Array) -> None:
    packed = pack_built_tree(bvh.IndexSpec(Triangles3()), data, payload, lo, hi)
    assert_type(packed, tuple[TreeData, TrianglesArrays3])
    ray = bind_rays(bvh.IndexSpec(Triangles3()), "first")
    assert_type(ray(bvh.IndexData(*packed), queries, queries, min_t=0., max_t=1.),
                tuple[jax.Array, jax.Array, jax.Array, jax.Array])


def explicit_records(
    tree: DeviceTree, geometry: TrianglesData3, point: wp.vec3,
    core: BoundaryCore, feature: SilhouetteMeta, coefficients: CoefficientMeta,
    pair: PointPair,
    robin_device: EuclideanRobinPrimitive[TrianglesData3, TriangleItem3, wp.vec3, wp.vec3,
                                          BoundaryCore, SilhouetteMeta],
    base_device: DevicePrimitiveSpec[TrianglesData3, TriangleItem3, wp.vec3],
) -> None:
    primitive = Triangles3()
    spec = bvh.IndexSpec(primitive)
    ops = Euclidean().bind_robin(primitive, FP32)
    explicit_metric = Euclidean.with_robin_geometry(primitive.robin_geometry)
    for query in (
        bind_robin_radius(bvh.IndexSpec(robin_device)),
        bind_robin_radius(bvh.IndexSpec(robin_device), metric=explicit_metric),
        bind_robin_radius(bvh.IndexSpec(base_device), ops),
        bind_robin_radius(spec, None, explicit_metric),
    ):
        assert_type(query.device(point, 10., tree, geometry, core, feature, coefficients), tuple[float, int])
    sample = bind_boundary_sample(spec)
    assert_type(bind_boundary_sample(spec, None, sample.region), BoundarySampleQuery[TrianglesArrays3, TrianglesData3, TriangleItem3, wp.vec3, wp.vec3])
    feature_primitive = primitive.silhouette_features.feature_spec.primitive
    assert_type(bind_silhouette(spec, predicate=Silhouette()).device(point, 10., tree, feature),
                tuple[wp.vec3, float, int, int])
    predicate = Silhouette.with_adjacent_normals(feature_primitive.adjacent_normals)
    metric = Angular.with_endpoints(feature_primitive.endpoints)
    assert_type(bind_silhouette(spec, metric, predicate=predicate).device(pair, 10., tree, feature),
                tuple[wp.vec3, float, int, int])


def composed_records(region_device: RegionDevicePrimitive[TrianglesData3, TriangleItem3, wp.vec3]) -> None:
    assert_type(VertexFeatures(Space2()), VertexFeatures)
    assert_type(EdgeFeatures(Space3()), EdgeFeatures)
    primitive = Triangles3()
    spec = bvh.IndexSpec(primitive)
    metric = Euclidean.with_robin_geometry(primitive.robin_geometry)
    assert_type(bind_robin_radius(spec, metric=metric),
                RobinQuery[TrianglesArrays3, TrianglesData3, TriangleItem3, wp.vec3,
                           BoundaryCoreData, BoundaryCore, SilhouetteData, SilhouetteMeta])
    assert_type(bind_robin_radius(spec, None, metric, core_host_type=BoundaryCoreData, feature_host_type=SilhouetteData),
                RobinQuery[TrianglesArrays3, TrianglesData3, TriangleItem3, wp.vec3,
                           BoundaryCoreData, BoundaryCore, SilhouetteData, SilhouetteMeta])
    assert_type(region_classify.bind(bvh.IndexSpec(region_device), classify_policy=primitive.classification.specialize(FP32)),
                region_classify.RegionClassifyQuery[Any, TrianglesData3, wp.vec3, BoundaryCore, BoundaryCore])
    assert_type(region_classify.bind(bvh.IndexSpec(region_device), classify_policy=primitive.classification.specialize(FP32),
                                     metadata_host_type=BoundaryCoreData),
                region_classify.RegionClassifyQuery[Any, TrianglesData3, wp.vec3, BoundaryCoreData, BoundaryCore])

    edges = bvh.IndexSpec(SilhouetteEdges3())
    assert_type(bind_nearest(edges, Angular(), predicate=Silhouette()),
                NearestQuery[SilhouetteEdgesArrays3, SilhouetteEdgesData3, SilhouetteItem3, wp.vec3, PointPair])
    assert_type(bind_knn(edges, 4, Angular(), predicate=Silhouette(), return_points=True),
                KnnQuery[SilhouetteEdgesArrays3, SilhouetteEdgesData3, SilhouetteItem3, wp.vec3, PointPair])
    assert_type(radius.bind(edges, Angular(), predicate=Silhouette()),
                radius.RadiusQuery[SilhouetteEdgesArrays3, SilhouetteEdgesData3, SilhouetteItem3, wp.vec3, PointPair])
