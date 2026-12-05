"""Executable third-party policies shared by typing checks and CPU tests.

The tiny point policy deliberately has two events per primitive, making it
possible to test stateful iteration independently of built-in intersections.
"""
from sengi.warp.contracts import CapabilityFamily
from sengi.util.precision import Arithmetic
from sengi.geometry.space import Space3
from sengi.warp.contracts import as_warp_function, Ray
from sengi.warp.contracts import warp_func, warp_struct
from typing import TYPE_CHECKING, NamedTuple, TypeVar, cast
import jax
import warp as wp
from sengi.metrics.nearest import projected_euclidean
from tests.typing.warp_api.real_extension import ExternalData, ExternalItem
from tests.typing.warp_api.native_math import squared_distance, vector_x
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sengi.boundary.data import BoundaryPreparationOps, BoundaryCore, BoundaryCoreData, ConeFeatures, FeatureSchema, SilhouetteFeatureOps, SilhouetteMeta
from sengi.warp.contracts import DeviceArray, PrimitiveSpec, WarpFunction, WarpType
from sengi.metrics.robin import CoarseNode, ConvertedScores, GeometryFeature, ItemLeaf, RobinOps
from sengi.boundary.indexed import INDEXED_FEATURE_SCHEMA, feature_points
from sengi.bvh import IndexSpec
from sengi.bvh.device_tree import DeviceTree, TreeData
from tests.typing.warp_api.real_extension import (
    ExternalArrays, VectorArray, external_bounds,
)
from sengi.primitives.points.types import PointsData3
from sengi.primitives.segments import Segments2
from sengi.util.headers import NativeHeaders

@warp_struct
class Cursor:
    index: int


@warp_struct
class ExternalMetadata:
    if TYPE_CHECKING:
        enabled: DeviceArray[int]
    else:
        enabled: wp.array(dtype=wp.int32)


class MetadataArrays(NamedTuple):
    enabled: jax.Array


@warp_func
def intersect(ray: Ray, minimum: float, maximum: float, data: ExternalData,
              slot: int, half_open: bool, store_times: bool) -> wp.vec2:
    t = float(slot + 1)
    if minimum <= t and t <= maximum:
        return wp.vec2(t, 1.0)
    return wp.vec2(0.0)


@warp_func
def next_hit(ray: Ray, minimum: float, maximum: float, data: ExternalData,
             slot: int, state: Cursor, half_open: bool,
             store_times: bool) -> tuple[Cursor, float, int]:
    result = Cursor()
    result.index = state.index + 1
    t = float(state.index + 1)
    if state.index < 2 and minimum <= t and t <= maximum:
        return result, t, 1
    return result, 0.0, 0


@warp_func
def metadata_valid(meta: ExternalMetadata) -> bool:
    return meta.enabled[0] != 0


@warp_func
def classification_event(point: wp.vec3, data: ExternalData, slot: int,
                         original: int, meta: ExternalMetadata) -> int:
    return 1


@warp_func
def sample(item: ExternalItem, uniforms: wp.vec2) -> tuple[wp.vec3, wp.vec3, float]:
    return item.position, wp.vec3(0.0, 1.0, 0.0), 1.0


@warp_func
def region_valid(query: float, cap: float) -> bool:
    return query >= 0.0 and cap >= 0.0


@warp_func
def region_overlaps(query: float, cap: float, lower: wp.vec3, upper: wp.vec3) -> bool:
    return True


@warp_func
def region_contains(query: float, cap: float, point: wp.vec3) -> bool:
    return True


@warp_func
def robin_valid(query: wp.vec3) -> bool:
    return True


@warp_func
def robin_node(query: wp.vec3, lower: wp.vec3, upper: wp.vec3,
               coefficients: wp.vec2) -> float:
    return 0.0


@warp_func
def robin_primitive(query: wp.vec3, item: ExternalItem, coefficient: float) -> float:
    # A point boundary uses its Euclidean distance as a conservative radius.
    return squared_distance(query, item.position)


@warp_func
def robin_feature(query: wp.vec3, a: wp.vec3, b: wp.vec3,
                  n0: wp.vec3, n1: wp.vec3) -> float:
    return 1.e30


@warp_func
def score_to_radius(score: float) -> float:
    return wp.sqrt(score)


@warp_func
def radius_to_score(radius: float) -> float:
    return radius * radius




@warp_struct
class FeatureData:
    if TYPE_CHECKING:
        positions: VectorArray
        slots: DeviceArray[int]
        starts: DeviceArray[int]
        lengths: DeviceArray[int]
    else:
        positions: wp.array(dtype=wp.vec3)
        slots: wp.array(dtype=wp.int32)
        starts: wp.array(dtype=wp.int32)
        lengths: wp.array(dtype=wp.int32)


class FeatureArrays(NamedTuple):
    positions: jax.Array
    slots: np.ndarray | jax.Array
    starts: np.ndarray | jax.Array
    lengths: np.ndarray | jax.Array


@warp_func
def feature_load(data: FeatureData, index: int) -> ExternalItem:
    item = ExternalItem()
    item.position = data.positions[data.slots[index]]
    return item


@warp_func
def feature_closest(query: wp.vec3, item: ExternalItem) -> wp.vec3:
    return item.position


@dataclass(frozen=True)
class ExternalFeatures:
    native: None = None
    space: Space3 = Space3()
    data_type: WarpType[FeatureData] = FeatureData
    load: WarpFunction[[FeatureData, int], ExternalItem] = feature_load
    bounds_of_item: WarpFunction[[ExternalItem], tuple[wp.vec3, wp.vec3]] = external_bounds
    item_type: WarpType[ExternalItem] = ExternalItem
    euclidean = CapabilityFamily(lambda arithmetic, space=space, data_type=data_type, load=load: projected_euclidean(space, data_type, load, feature_closest, arithmetic=arithmetic))



def prepare_core(data: ExternalArrays) -> BoundaryCoreData:
    count = data.positions.shape[0]
    return BoundaryCoreData(data.positions, np.zeros((count, 0), dtype=np.int32),
        np.ones((1,), dtype=np.int32), np.zeros(data.positions.shape, dtype=np.float32), np.ones((count,)))


def pack_core(core: BoundaryCoreData, data: ExternalArrays, tree: TreeData,
              geometry: ExternalArrays) -> BoundaryCoreData:
    ids = tree.prim_ids
    return BoundaryCoreData(np.asarray(core.vertices), np.asarray(core.indices)[ids],
        np.asarray(core.closed), np.asarray(core.primitive_normal)[ids],
        np.asarray(core.primitive_measure)[ids])


# This small adapter describes a single-leaf point boundary. Production adapters
# would construct feature references for each tree node, as the builtins do.
def build_single_leaf_features(core: BoundaryCoreData, tree: object,
                               data: ExternalArrays) -> FeatureArrays:
    return FeatureArrays(data.positions, np.arange(len(data.positions), dtype=np.int32),
        np.zeros((1,), dtype=np.int32), np.array([len(data.positions)], dtype=np.int32))


@warp_func
def feature_offset(meta: FeatureData, node: int) -> int:
    return meta.starts[node]


@warp_func
def feature_count(meta: FeatureData, node: int) -> int:
    return meta.lengths[node]


@warp_func
def feature_reference(meta: FeatureData, slot: int) -> int:
    return meta.slots[slot]


@wp.func
def feature_arrays(meta: FeatureData):
    return meta.starts, meta.lengths, meta.slots


external_preparation = BoundaryPreparationOps(prepare_core, pack_core)
external_features: SilhouetteFeatureOps[ExternalArrays, BoundaryCoreData, FeatureArrays, FeatureData, ExternalItem, wp.vec3, ExternalFeatures] = SilhouetteFeatureOps(
    build_single_leaf_features, IndexSpec(ExternalFeatures()),
    FeatureSchema[FeatureArrays, FeatureData](lambda meta: meta.starts, lambda meta: meta.lengths,
                  lambda meta: meta.slots, feature_offset, feature_count, feature_reference,
                  as_warp_function(feature_arrays)),
)


@wp.func_native("return fixture::full_cone_visible(tree.node_left, meta.node_feature_count, node);")
def full_cone_visibility(viewpoint: wp.vec3, tree: DeviceTree, meta: SilhouetteMeta, node: int) -> bool: ...


segment_features = Segments2().silhouette_features
cone_features = ConeFeatures(
    segment_features.build, segment_features.feature_spec, segment_features.schema,
    native=NativeHeaders((Path(__file__).resolve().parent / "native",), ("unfiltered_cone.h",)),
    visibility=cast(WarpFunction[[wp.vec3, DeviceTree, SilhouetteMeta, int], bool], full_cone_visibility),
)


@warp_func
def builtin_intersect(ray: Ray, minimum: float, maximum: float, data: PointsData3,
                      slot: int, half_open: bool, store_times: bool) -> wp.vec2:
    # A point on the +X unit ray intersects at its X coordinate.
    t = vector_x(data.a[slot])
    if minimum <= t and t <= maximum:
        return wp.vec2(t, 1.0)
    return wp.vec2(0.0)


HostT = TypeVar("HostT")


@dataclass(frozen=True)
class ExternalRobinMetric:
    """An external metric opts into Robin queries through the same capability."""

    native: None = None

    def bind_robin(self, primitive: PrimitiveSpec[HostT, ExternalData, ExternalItem, wp.vec3], arithmetic: Arithmetic
                   ) -> RobinOps[wp.vec3, ExternalData, ExternalItem, BoundaryCore, SilhouetteMeta]:
        return make_robin_ops()


def bind_prepacked_feature():
    from sengi import bvh
    from sengi.queries import nearest

    return nearest.bind(bvh.IndexSpec(ExternalFeatures()))


def make_robin_ops() -> RobinOps[wp.vec3, ExternalData, ExternalItem, BoundaryCore, SilhouetteMeta]:
    return RobinOps(wp.vec3, (3,), BoundaryCore, SilhouetteMeta, INDEXED_FEATURE_SCHEMA, robin_valid,
                    CoarseNode(robin_node), ItemLeaf(robin_primitive), GeometryFeature(robin_feature, feature_points),
                    ConvertedScores(radius_to_score, score_to_radius))
