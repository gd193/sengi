"""Exact diagnostics prove query callback and payload links are enforced."""
from sengi.geometry.space import Space3
from sengi.queries.domain import SingleRayOps, RayIteratorOps
from sengi.bvh.device_tree import TreeData
from sengi import bvh
import jax
import warp as wp
from sengi.boundary.classification import ClassificationOps
from sengi.warp.contracts import Ray

from sengi.boundary.sampling import MeasureOps
from sengi.queries.boundary_sample import RegionOps
from sengi.warp.contracts import warp_func
from sengi.queries.overlap import bind as bind_overlap
from sengi.queries.rays import bind as bind_rays
from tests.typing.warp_api.real_extension import ExternalData, ExternalItem, ExternalPoints
from tests.typing.warp_api.query_extension import (
    Cursor, ExternalMetadata, classification_event, intersect, metadata_valid,
    region_overlaps, region_valid,
)
from sengi.boundary.data import BoundaryCore, SilhouetteMeta
from sengi.queries.boundary_sample import bind as bind_boundary_sample
from sengi.queries.classification import bind as bind_classification
from sengi.queries.robin_radius import bind as bind_robin_radius
from tests.typing.warp_api.query_extension import FeatureArrays
from sengi.primitives.points import Points3
from sengi.primitives.points.types import PointsData3
from tests.typing.warp_api.query_extension import builtin_intersect
from sengi.metrics.nearest import projected_euclidean
from sengi.bvh.device_tree import DeviceTree
from sengi.metrics.robin import CoefficientMeta, DataNode, ItemLeaf
from tests.typing.warp_api.real_extension import ExternalArrays, external_load

class OtherData: ...
class OtherItem: ...
class OtherMetadata: ...

@warp_func
def wrong_intersect(ray: Ray, minimum: float, maximum: float, data: OtherData,
                    slot: int, half_open: bool, store_times: bool) -> wp.vec2:
    return wp.vec2(0.0)

@warp_func
def wrong_state(ray: Ray, minimum: float, maximum: float, data: ExternalData,
                slot: int, state: int, half_open: bool,
                store_times: bool) -> tuple[int, float, int]:
    return state, 0.0, 0

@warp_func
def wrong_event(point: wp.vec3, data: OtherData, slot: int, original: int,
                meta: ExternalMetadata) -> int:
    return 0

@warp_func
def wrong_valid(meta: OtherMetadata) -> bool:
    return True

@warp_func
def wrong_sample(item: OtherItem, uniforms: wp.vec2) -> tuple[wp.vec3, wp.vec3, float]:
    return wp.vec3(0.0), wp.vec3(0.0), 1.0

@warp_func
def wrong_contains(query: float, cap: float, point: wp.vec2) -> bool:
    return True

bad_geometry: SingleRayOps[ExternalData] = SingleRayOps[ExternalData](intersect=wrong_intersect)  # expect: reportArgumentType
bad_state: RayIteratorOps[ExternalData, Cursor] = RayIteratorOps[ExternalData, Cursor](state_type=Cursor, next_hit=wrong_state)  # expect: reportArgumentType
bad_event: ClassificationOps[wp.vec3, ExternalData, ExternalMetadata] = ClassificationOps[wp.vec3, ExternalData, ExternalMetadata](ExternalMetadata, metadata_valid, wrong_event)  # expect: reportArgumentType
bad_metadata: ClassificationOps[wp.vec3, ExternalData, ExternalMetadata] = ClassificationOps[wp.vec3, ExternalData, ExternalMetadata](ExternalMetadata, wrong_valid, classification_event)  # expect: reportArgumentType
bad_item: MeasureOps[ExternalItem, wp.vec3, object] = MeasureOps[ExternalItem, wp.vec3, object](wrong_sample, lambda _: 1.0)  # expect: reportArgumentType
bad_point: RegionOps[float, wp.vec3] = RegionOps[float, wp.vec3](float, (), region_valid, region_overlaps, wrong_contains)  # expect: reportArgumentType
bind_rays(bvh.IndexSpec(ExternalPoints()), ops=SingleRayOps[OtherData](intersect=wrong_intersect))  # expect: reportArgumentType # expect: reportCallIssue


def payloads(tree: TreeData, array: jax.Array, wrong: OtherData) -> None:
    ray = bind_rays(bvh.IndexSpec(ExternalPoints()), ops=SingleRayOps[ExternalData](intersect=intersect))
    ray(bvh.IndexData(tree, wrong), array, array)  # expect: reportArgumentType
    overlap = bind_overlap(bvh.IndexSpec(ExternalPoints()))
    overlap(bvh.IndexData(tree, wrong), array, array)  # expect: reportArgumentType
    overlap(bvh.IndexData(tree, ExternalArrays(array)), array, array, order=array)  # expect: reportArgumentType


@warp_func
def wrong_return(ray: Ray, minimum: float, maximum: float, data: ExternalData,
                 slot: int, half_open: bool, store_times: bool) -> float:
    return 0.0

@warp_func
def wrong_cursor_return(ray: Ray, minimum: float, maximum: float, data: ExternalData,
                        slot: int, state: Cursor, half_open: bool,
                        store_times: bool) -> tuple[int, float, int]:
    return 0, 0.0, 0

@warp_func
def wrong_sample_return(item: ExternalItem, uniforms: wp.vec2) -> tuple[wp.vec3, wp.vec2, float]:
    return wp.vec3(0.0), wp.vec2(0.0), 1.0

@warp_func
def wrong_robin(query: wp.vec3, item: OtherItem, coefficient: float) -> float:
    return 0.0

bad_ray_return: SingleRayOps[ExternalData] = SingleRayOps[ExternalData](intersect=wrong_return)  # expect: reportArgumentType
bad_cursor_return: RayIteratorOps[ExternalData, Cursor] = RayIteratorOps[ExternalData, Cursor](state_type=Cursor, next_hit=wrong_cursor_return)  # expect: reportArgumentType
bad_sample_return: MeasureOps[ExternalItem, wp.vec3, object] = MeasureOps[ExternalItem, wp.vec3, object](wrong_sample_return, lambda _: 1.0)  # expect: reportArgumentType
bad_robin_item = ItemLeaf[wp.vec3, ExternalItem](wrong_robin)  # expect: reportArgumentType


def more_payloads(tree: TreeData, array: jax.Array, wrong: OtherData) -> None:
    from tests.typing.warp_api.query_valid import classification, measure, region, robin
    sample_query = bind_boundary_sample(bvh.IndexSpec(ExternalPoints()), measure, region)
    classify_query = bind_classification(bvh.IndexSpec(ExternalPoints()), classification)
    robin_query = bind_robin_radius(bvh.IndexSpec(ExternalPoints()), robin)
    from sengi.boundary.sampling import SamplingData
    from sengi.boundary.robin import RobinData, CoefficientData
    from sengi.boundary.data import BoundaryCoreData, BoundaryData, SilhouetteData
    sampling = SamplingData(bvh.IndexData(tree, wrong), array, array)
    sample_query(sampling, array, 1.0, array)  # expect: reportArgumentType
    classify_query(BoundaryData(bvh.IndexData(tree, wrong), ExternalMetadata(), None), array)  # expect: reportArgumentType
    metadata = RobinData(bvh.IndexData(tree, wrong), BoundaryCoreData(array, array, array, array, array),
        SilhouetteData(array, array, array, array, array, array, array, array, array, array),
        CoefficientData(array, array))
    robin_query(metadata, array)  # expect: reportArgumentType

bind_rays(bvh.IndexSpec(Points3()), ops=SingleRayOps[ExternalData](intersect=intersect))  # expect: reportArgumentType # expect: reportCallIssue
bind_rays(bvh.IndexSpec(ExternalPoints()), ops=SingleRayOps[PointsData3](intersect=builtin_intersect))  # expect: reportArgumentType # expect: reportCallIssue


@warp_func
def wrong_closest(query: wp.vec3, item: OtherItem) -> wp.vec3:
    return query

@warp_func
def wrong_robin_metadata(query: wp.vec3, tree: DeviceTree, data: ExternalData,
                         core: OtherMetadata, feature: SilhouetteMeta,
                         coefficients: CoefficientMeta, node: int) -> float:
    return 0.0

bad_robin_metadata = DataNode[wp.vec3, ExternalData, BoundaryCore, SilhouetteMeta](wrong_robin_metadata)  # expect: reportArgumentType


projected_euclidean(Space3(), ExternalData, external_load, wrong_closest)  # expect: reportArgumentType


def feature_payloads(tree: TreeData, array: jax.Array, wrong: OtherData,
                     geometry: ExternalArrays, features: FeatureArrays) -> None:
    from sengi.boundary.data import BoundaryCoreData, BoundaryData
    from tests.typing.warp_api.query_valid import silhouette_query, star_query, classify
    core = BoundaryCoreData(array, array, array, array, array)
    silhouette_query(BoundaryData(bvh.IndexData(tree, wrong), core, features), array)  # expect: reportArgumentType
    silhouette_query(BoundaryData(bvh.IndexData(tree, geometry), core, geometry), array)  # expect: reportArgumentType
    star_query(BoundaryData(bvh.IndexData(tree, wrong), core, features), array, 1.0)  # expect: reportArgumentType
    star_query(BoundaryData(bvh.IndexData(tree, geometry), core, geometry), array, 1.0)  # expect: reportArgumentType
    classify(BoundaryData(bvh.IndexData(tree, geometry), OtherMetadata(), None), array)  # expect: reportArgumentType


def wrong_robin_host_metadata(tree: TreeData, geometry: ExternalArrays, array: jax.Array) -> None:
    from tests.typing.warp_api.query_valid import robin_query
    from sengi.boundary.robin import RobinData, CoefficientData
    robin_query(RobinData(bvh.IndexData(tree, geometry), OtherMetadata(), OtherMetadata(), CoefficientData(array, array)), array)  # expect: reportArgumentType


# Implicit queries require declared capability records.
bind_boundary_sample(bvh.IndexSpec(ExternalPoints()))  # expect: reportArgumentType # expect: reportCallIssue
bind_robin_radius(bvh.IndexSpec(ExternalPoints()))  # expect: reportArgumentType # expect: reportCallIssue
bind_classification(bvh.IndexSpec(ExternalPoints()))  # expect: reportArgumentType # expect: reportCallIssue
