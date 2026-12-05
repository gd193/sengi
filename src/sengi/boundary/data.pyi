from dataclasses import dataclass
from typing import Any, Callable, Generic, NamedTuple, Protocol, TypeVar, runtime_checkable
import warp as wp
from jax.typing import ArrayLike
from sengi.util.precision import Arithmetic
from sengi.warp.contracts import Capability, DevicePrimitiveSpec, DeviceArray, PrimitiveSpec, WarpFunction
from sengi.bvh.index import DeviceIndexSpec, IndexData
from sengi.bvh.device_tree import DeviceTree, TreeData
from sengi.metrics.nearest import PredicateContext
from sengi.util.headers import NativeHeaderProvider, NativeHeaders
H = TypeVar("H")
D = TypeVar("D")
P = TypeVar("P")
CH = TypeVar("CH")
FH = TypeVar("FH")
FD = TypeVar("FD")
FI = TypeVar("FI")


class _BoundaryIndices(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...
    def __getitem__(self, index: tuple[int, int]) -> int: ...

class BoundaryCore:
    vertices: DeviceArray[wp.vec3]
    indices: _BoundaryIndices
    closed: DeviceArray[int]
    primitive_normal: DeviceArray[wp.vec3]
    primitive_measure: DeviceArray[float]
class SilhouetteMeta:
    feature_a: DeviceArray[wp.vec3]
    feature_b: DeviceArray[wp.vec3]
    feature_n0: DeviceArray[wp.vec3]
    feature_n1: DeviceArray[wp.vec3]
    feature_refs: DeviceArray[int]
    node_feature_offset: DeviceArray[int]
    node_feature_count: DeviceArray[int]
    node_cone_axis: DeviceArray[wp.vec3]
    node_cone_sin_cos: DeviceArray[wp.vec2]
    node_cone_radius: DeviceArray[float]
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


@runtime_checkable
class FeaturePredicate(NativeHeaderProvider, Protocol[PredicatePrimitive, FI]):
    def bind(self, primitive: PredicatePrimitive, context: PredicateContext[Q], arithmetic: Arithmetic) -> WarpFunction[[Q, FI], bool]: ...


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


@dataclass(frozen=True, kw_only=True)
class PredicateFeatures(SilhouetteFeatureOps[FeatureGeometry, FeatureCore, FH, FD, FI, P, PredicatedFeature]):
    predicate: FeaturePredicate[PredicatedFeature, FI]


@dataclass(frozen=True, kw_only=True)
class ConeFeatures(SilhouetteFeatureOps[FeatureGeometry, FeatureCore, FH, FD, FeatureItem, P, FP]):
    visibility: WarpFunction[[wp.vec3, DeviceTree, FD, int], bool]

@dataclass(frozen=True, kw_only=True)
class ConePredicateFeatures(ConeFeatures[FeatureGeometry, FeatureCore, FH, FD, FI, P, PredicatedFeature]):
    predicate: FeaturePredicate[PredicatedFeature, FI]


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



CONE_VISIBILITY_HEADERS: NativeHeaders
cone_visibility: WarpFunction[[wp.vec3, DeviceTree, SilhouetteMeta, int], bool]
