"""Device calls keep query, geometry, metadata and buffer types."""
from sengi import bvh
from typing import Any, Callable, assert_type

import jax
import numpy as np
from numpy.typing import NDArray
import warp as wp
from sengi.warp.contracts import DeviceArray, DeviceArray2D, SpaceSpec, validate_warp_callbacks
from sengi.warp.device import configure_query_kernel
from sengi.bvh.device_tree import DeviceTree, IndexSchema, TreeData, pack_built_tree
from sengi.bvh.tree import BVHPayload, validate_tree
from sengi.jax.ffi import flatten_vector_queries
from sengi.metrics.nearest import Euclidean
from sengi.primitives.points import Points
from sengi.primitives.points.types import PointsData2, PointsData3
from sengi.primitives.triangles.types import TrianglesArrays3, TrianglesData3
from sengi.primitives.triangles import Triangles
from sengi.boundary.data import BoundaryCore, SilhouetteMeta
from sengi.boundary.sampling import SamplingMeta
from sengi.boundary.robin import CoefficientMeta
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.knn import bind as bind_knn
from sengi.queries.rays import bind as bind_rays
from sengi.queries.classification import bind as bind_classification
from sengi.queries.boundary_sample import bind as bind_boundary_sample
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.queries.star_radius import bind as bind_star_radius
from sengi.queries.robin_radius import bind as bind_robin_radius


def point_queries(tree: DeviceTree, geometry: PointsData3, point: wp.vec3,
                  values: DeviceArray2D[float], ids: DeviceArray2D[int],
                  points: DeviceArray2D[wp.vec3]) -> None:
    nearest = bind_nearest(bvh.IndexSpec(Points()), Euclidean())
    assert_type(nearest.kernel, wp.Kernel)
    assert_type(nearest.device(point, 10., tree, geometry), tuple[wp.vec3, float, int, int])
    knn = bind_knn(bvh.IndexSpec(Points()), 4, Euclidean())
    assert_type(knn.check_batch, Callable[[int], None] | None)
    assert_type(knn.device(point, 10., tree, geometry, values, ids, 0), tuple[int, int])
    knn_points = bind_knn(bvh.IndexSpec(Points()), 4, Euclidean(), return_points=True)
    assert_type(knn_points.device(point, 10., tree, geometry, values, points, 0), tuple[int, int])



def planar_point_queries(tree: DeviceTree, geometry: PointsData2, point: wp.vec2) -> None:
    primitive = Points(2)
    assert_type(primitive.space, SpaceSpec[wp.vec2])
    nearest = bind_nearest(bvh.IndexSpec(primitive), Euclidean())
    assert_type(nearest.device(point, 10., tree, geometry), tuple[wp.vec2, float, int, int])

def boundaries(tree: DeviceTree, geometry: TrianglesData3, point: wp.vec3,
               core: BoundaryCore, feature: SilhouetteMeta, sampling: SamplingMeta, coefficients: CoefficientMeta,
               times: DeviceArray[float], ids: DeviceArray[int], counts: DeviceArray[int], statuses: DeviceArray[int],
               all_times: DeviceArray2D[float], all_ids: DeviceArray2D[int]) -> None:
    first = bind_rays(bvh.IndexSpec(Triangles()), 'first')
    validate_warp_callbacks(first.device, None)
    first.device(point, point, 0., 10., -1, tree, geometry, times, ids, counts, statuses, 0)
    bind_rays(bvh.IndexSpec(Triangles()), 'any').device(point, point, 0., 10., -1, tree, geometry, counts, statuses, 0)
    bind_rays(bvh.IndexSpec(Triangles()), 'count').device(point, point, 0., 10., -1, tree, geometry, counts, statuses, 0)
    bind_rays(bvh.IndexSpec(Triangles()), 'all').device(point, point, 0., 10., -1, tree, geometry, all_times, all_ids, counts, statuses, 0)
    assert_type(bind_classification(bvh.IndexSpec(Triangles())).device(point, tree, geometry, core), tuple[float, int])
    assert_type(bind_silhouette(bvh.IndexSpec(Triangles())).device(point, 10., tree, feature), tuple[wp.vec3, float, int, int])
    assert_type(bind_star_radius(bvh.IndexSpec(Triangles())).device(point, 10., tree, feature), tuple[float, int])
    assert_type(bind_robin_radius(bvh.IndexSpec(Triangles())).device(point, 10., tree, geometry, core, feature, coefficients), tuple[float, int])
    assert_type(bind_boundary_sample(bvh.IndexSpec(Triangles())).device(point, 10., point, tree, geometry, sampling), tuple[wp.vec3, wp.vec3, float, int, int])


def configure(kernel: wp.Kernel) -> None:
    spec = bvh.IndexSpec(Triangles())
    silhouette = bind_silhouette(spec)
    star = bind_star_radius(spec)
    assert_type(silhouette.build_options, wp.ModuleBuildOptions)
    assert_type(star.build_options, wp.ModuleBuildOptions)
    configure_query_kernel(kernel, silhouette, star)


def host_payload(tree: TreeData, queries: jax.Array) -> None:
    assert_type(tree.schema, IndexSchema)
    assert_type(tree.schema.spec, bvh.IndexSpec[Any])
    assert_type(validate_tree(tree, 2), tuple[dict[str, NDArray[np.int32]], list[int]])
    assert_type(flatten_vector_queries(queries, 3), tuple[jax.Array, tuple[int, ...]])


def host_triangle_payload(data: TrianglesArrays3, payload: BVHPayload, lo: NDArray[np.float32],
                          hi: NDArray[np.float32], queries: jax.Array) -> None:
    packed = pack_built_tree(Triangles(), data, payload, lo, hi)
    assert_type(packed, tuple[TreeData, TrianglesArrays3])
    ray = bind_rays(bvh.IndexSpec(Triangles()), "first")
    assert_type(ray(bvh.IndexData(*packed), queries, queries, min_t=0., max_t=1.),
                tuple[jax.Array, jax.Array, jax.Array, jax.Array])
