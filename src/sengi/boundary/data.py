"""Boundary preparation and silhouette feature capability records."""
from dataclasses import dataclass
from typing import Any, Callable, Generic, NamedTuple, Protocol, TypeVar, runtime_checkable

import jax
from jax.typing import ArrayLike
import warp as wp

from sengi.util.precision import Arithmetic
from sengi.warp.contracts import Capability, DeviceArray, DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, as_warp_function, warp_struct
from sengi.bvh.index import DeviceIndexSpec, IndexData
from sengi.metrics.nearest import PredicateContext
from sengi.util.headers import NativeHeaderProvider, NativeHeaders, package_headers, resolve_native_headers
from sengi.bvh.device_tree import DeviceTree, TreeData


@warp_struct
class BoundaryCore:
    vertices: wp.array(dtype=wp.vec3)
    indices: wp.array2d(dtype=wp.int32)
    closed: wp.array(dtype=wp.int32)
    primitive_normal: wp.array(dtype=wp.vec3)
    primitive_measure: wp.array(dtype=wp.float32)


@warp_struct
class SilhouetteMeta:
    feature_a: wp.array(dtype=wp.vec3)
    feature_b: wp.array(dtype=wp.vec3)
    feature_n0: wp.array(dtype=wp.vec3)
    feature_n1: wp.array(dtype=wp.vec3)
    feature_refs: wp.array(dtype=wp.int32)
    node_feature_offset: wp.array(dtype=wp.int32)
    node_feature_count: wp.array(dtype=wp.int32)
    node_cone_axis: wp.array(dtype=wp.vec3)
    node_cone_sin_cos: wp.array(dtype=wp.vec2)
    node_cone_radius: wp.array(dtype=wp.float32)


class BoundaryCoreData(NamedTuple):
    vertices: ArrayLike
    indices: ArrayLike
    closed: ArrayLike
    primitive_normal: ArrayLike
    primitive_measure: ArrayLike


class SilhouetteData(NamedTuple):
    feature_a: ArrayLike
    feature_b: ArrayLike
    feature_n0: ArrayLike
    feature_n1: ArrayLike
    feature_refs: ArrayLike
    node_feature_offset: ArrayLike
    node_feature_count: ArrayLike
    node_cone_axis: ArrayLike
    node_cone_sin_cos: ArrayLike
    node_cone_radius: ArrayLike


H = TypeVar("H")
D = TypeVar("D")
P = TypeVar("P")
CH = TypeVar("CH")
FH = TypeVar("FH")
FD = TypeVar("FD")
FI = TypeVar("FI")


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class BoundaryData(Generic[H, CH, FH]):
    """Packed index and boundary metadata prepared together."""

    data: IndexData[H]
    core: CH
    silhouette: FH


I = TypeVar("I")
FP = TypeVar("FP", bound=DevicePrimitiveSpec[Any, Any, Any], covariant=True)
PredicatePrimitive = TypeVar("PredicatePrimitive", contravariant=True)
PredicatedFeature = TypeVar("PredicatedFeature", bound=DevicePrimitiveSpec[Any, Any, Any])
Q = TypeVar("Q")


@dataclass(frozen=True)
class BoundaryPreparationOps(Generic[H, CH]):
    prepare: Callable[[H], CH]
    pack_core: Callable[[CH, H, TreeData, H], CH]


@runtime_checkable
class _HasBoundaryPreparation(Protocol):
    @property
    def boundary_preparation(self) -> BoundaryPreparationOps[Any, Any]: ...


BOUNDARY_PREPARATION = Capability(_HasBoundaryPreparation, lambda provider: provider.boundary_preparation, BoundaryPreparationOps)


@runtime_checkable
class BoundaryPreparationPrimitive(PrimitiveSpec[H, D, I, P], Protocol[H, D, I, P, CH]):
    @property
    def boundary_preparation(self) -> BoundaryPreparationOps[H, CH]: ...


@dataclass(frozen=True)
class FeatureSchema(Generic[FH, FD]):
    offsets: Callable[[FH], ArrayLike]
    counts: Callable[[FH], ArrayLike]
    references: Callable[[FH], ArrayLike]
    offset_at: WarpFunction[[FD, int], int]
    count_at: WarpFunction[[FD, int], int]
    reference_at: WarpFunction[[FD, int], int]
    arrays: WarpFunction[[FD], tuple[DeviceArray[int], DeviceArray[int], DeviceArray[int]]]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        for callback in (self.offset_at, self.count_at, self.reference_at, self.arrays):
            as_warp_function(callback)


@runtime_checkable
class FeaturePredicate(NativeHeaderProvider, Protocol[PredicatePrimitive, FI]):
    def bind(self, primitive: PredicatePrimitive, context: PredicateContext[Q], arithmetic: Arithmetic) -> WarpFunction[[Q, FI], bool]: ...


def _validate_feature_predicate(predicate):
    if not isinstance(predicate, FeaturePredicate) or not callable(predicate.bind):
        raise TypeError("Feature predicate must implement a callable bind and declare native headers")
    resolve_native_headers(predicate)


FeatureGeometry = TypeVar("FeatureGeometry", contravariant=True)
FeatureCore = TypeVar("FeatureCore", contravariant=True)
FeatureItem = TypeVar("FeatureItem", covariant=True)
FeatureHost = TypeVar("FeatureHost", covariant=True)


class FeatureBuilder(Protocol[FeatureGeometry, FeatureCore, FeatureHost]):
    """Build feature metadata from the packed tree, source-order core, and leaf-order geometry."""

    def __call__(self, core: FeatureCore, tree: TreeData, packed_geometry: FeatureGeometry, /) -> FeatureHost: ...


@dataclass(frozen=True)
class SilhouetteFeatureOps(Generic[FeatureGeometry, FeatureCore, FH, FD, FeatureItem, P, FP]):
    """Feature construction and the device ABI shared by the schema and index."""

    build: FeatureBuilder[FeatureGeometry, FeatureCore, FH]
    feature_spec: DeviceIndexSpec[FP, FD, FeatureItem, P]
    schema: FeatureSchema[FH, FD]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)


@dataclass(frozen=True, kw_only=True)
class PredicateFeatures(SilhouetteFeatureOps[FeatureGeometry, FeatureCore, FH, FD, FI, P, PredicatedFeature]):
    predicate: FeaturePredicate[PredicatedFeature, FI]

    def __post_init__(self):
        super().__post_init__()
        _validate_feature_predicate(self.predicate)


@dataclass(frozen=True, kw_only=True)
class ConeFeatures(SilhouetteFeatureOps[FeatureGeometry, FeatureCore, FH, FD, FeatureItem, P, FP]):
    visibility: WarpFunction[[wp.vec3, DeviceTree, FD, int], bool]

    def __post_init__(self):
        super().__post_init__()
        as_warp_function(self.visibility)


@dataclass(frozen=True, kw_only=True)
class ConePredicateFeatures(ConeFeatures[FeatureGeometry, FeatureCore, FH, FD, FI, P, PredicatedFeature]):
    predicate: FeaturePredicate[PredicatedFeature, FI]

    def __post_init__(self):
        super().__post_init__()
        _validate_feature_predicate(self.predicate)


@runtime_checkable
class _HasSilhouetteFeatures(Protocol):
    @property
    def silhouette_features(self) -> SilhouetteFeatureOps[Any, Any, Any, Any, Any, Any, Any]: ...


SILHOUETTE_FEATURES = Capability(_HasSilhouetteFeatures, lambda provider: provider.silhouette_features,
                                 SilhouetteFeatureOps)


@runtime_checkable
class SilhouetteFeatureDevicePrimitive(DevicePrimitiveSpec[D, I, P],
                                       Protocol[D, I, P, FeatureGeometry, FeatureCore, FH, FD, FeatureItem, FP]):
    @property
    def silhouette_features(self) -> SilhouetteFeatureOps[FeatureGeometry, FeatureCore, FH, FD, FeatureItem, P, FP]: ...


class SilhouetteFeaturePrimitive(PrimitiveSpec[H, D, I, P],
                                 SilhouetteFeatureDevicePrimitive[D, I, P, H, FeatureCore, FH, FD, FeatureItem, FP],
                                 Protocol[H, D, I, P, FeatureCore, FH, FD, FeatureItem, FP]):
    """Host-packable primitive with silhouette feature construction."""


class PreparedFeaturePrimitive(BoundaryPreparationPrimitive[H, D, I, P, CH],
                               SilhouetteFeaturePrimitive[H, D, I, P, CH, FH, FD, FeatureItem, FP],
                               Protocol[H, D, I, P, CH, FH, FD, FeatureItem, FP]):
    """Primitive with both core preparation and silhouette features."""


CONE_VISIBILITY_HEADERS = package_headers(
    "boundary", "silhouette.h", dependencies=("geometry/native/cone_height.h",),
)


@wp.func_native("return bvh::cone_may_have_silhouette(viewpoint, node, tree.node_lower, tree.node_upper, meta.node_cone_sin_cos, meta.node_cone_axis, meta.node_cone_radius);")
def cone_visibility(viewpoint: wp.vec3, tree: DeviceTree, meta: SilhouetteMeta, node: int) -> bool: ...
