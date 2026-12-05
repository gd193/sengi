"""Metric contracts and specialization for conservative Robin bounds."""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from threading import RLock
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

import warp as wp

from sengi.util.precision import Arithmetic, FP32
from sengi.geometry.point_operations import SEGMENT_DISTANCE_HEADERS
from sengi.geometry.scalars import NAN_HEADERS, quiet_nan
from sengi.bvh.device_tree import DeviceTree
from sengi.warp.contracts import (
    Capability, DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, WarpType,
    as_warp_function, warp_struct,
)
from sengi.util.headers import (
    NativeHeaderProvider, NativeHeaders, merge_native_headers, package_headers, resolve_native_headers,
)

H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")
Q = TypeVar("Q")
CD = TypeVar("CD")
FD = TypeVar("FD")
PrIn = TypeVar("PrIn", contravariant=True)


@warp_struct
class CoefficientMeta:
    primitive_bounds: wp.array(dtype=wp.vec2)
    node_bounds: wp.array(dtype=wp.vec2)


@runtime_checkable
class FeatureReferences(NativeHeaderProvider, Protocol[FD]):
    @property
    def offset_at(self) -> WarpFunction[[FD, int], int]: ...
    @property
    def count_at(self) -> WarpFunction[[FD, int], int]: ...
    @property
    def reference_at(self) -> WarpFunction[[FD, int], int]: ...


def _validate_references(references):
    if not isinstance(references, FeatureReferences):
        raise TypeError("Robin references must declare offset_at, count_at, reference_at and native")
    resolve_native_headers(references)
    for callback in (references.offset_at, references.count_at, references.reference_at):
        as_warp_function(callback)


@dataclass(frozen=True)
class RadiusScores:
    """Use radii directly as traversal scores."""

    native = None


@dataclass(frozen=True)
class ConvertedScores:
    to_score: WarpFunction[[float], float]
    to_distance: WarpFunction[[float], float]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.to_score)
        as_warp_function(self.to_distance)


@dataclass(frozen=True)
class CoarseNode(Generic[Q]):
    bound: WarpFunction[[Q, wp.vec3, wp.vec3, wp.vec2], float]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.bound)


@dataclass(frozen=True)
class DataNode(Generic[Q, D, CD, FD]):
    refine: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int], float]
    native: NativeHeaders | None = field(default=None, kw_only=True)

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.refine)


@dataclass(frozen=True)
class FusedNode(Generic[Q, D, CD, FD]):
    visit: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int, wp.vec3, wp.vec3, float],
                        tuple[float, float, bool, bool]]
    native: NativeHeaders | None = field(default=None, kw_only=True)

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.visit)


@dataclass(frozen=True)
class ResumableFusedNode(FusedNode[Q, D, CD, FD]):
    coarse: CoarseNode[Q]

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.coarse, CoarseNode):
            raise TypeError("ResumableFusedNode requires a CoarseNode")


@dataclass(frozen=True)
class ItemLeaf(Generic[Q, I]):
    bound: WarpFunction[[Q, I, float], float]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.bound)


@dataclass(frozen=True)
class RangeLeaf(Generic[Q, D, CD]):
    bound: WarpFunction[[Q, D, CD, CoefficientMeta, int, int, float], float]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.bound)


@dataclass(frozen=True)
class GeometryFeature(Generic[Q, FD]):
    bound: WarpFunction[[Q, wp.vec3, wp.vec3, wp.vec3, wp.vec3], float]
    read: WarpFunction[[FD, int], tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.bound)
        as_warp_function(self.read)


@dataclass(frozen=True)
class DataFeature(Generic[Q, D, CD, FD]):
    bound: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int, int], float]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.bound)


@dataclass(frozen=True)
class RobinOps(Generic[Q, D, I, CD, FD]):
    """Static strategies for bounding Robin radii, including feature candidates."""
    query_type: WarpType[Q]
    query_shape: tuple[int, ...]
    core_type: WarpType[CD]
    feature_type: WarpType[FD]
    references: FeatureReferences[FD]
    valid: WarpFunction[[Q], bool]
    node: CoarseNode[Q] | DataNode[Q, D, CD, FD] | FusedNode[Q, D, CD, FD]
    leaf: ItemLeaf[Q, I] | RangeLeaf[Q, D, CD]
    feature: GeometryFeature[Q, FD] | DataFeature[Q, D, CD, FD]
    scores: RadiusScores | ConvertedScores = RadiusScores()
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        _validate_references(self.references)
        as_warp_function(self.valid)
        if not isinstance(self.node, (CoarseNode, DataNode, FusedNode)):
            raise TypeError("RobinOps requires a node strategy")
        if not isinstance(self.leaf, (ItemLeaf, RangeLeaf)):
            raise TypeError("RobinOps requires a leaf strategy")
        if not isinstance(self.feature, (GeometryFeature, DataFeature)):
            raise TypeError("RobinOps requires a feature strategy")
        if not isinstance(self.scores, (RadiusScores, ConvertedScores)):
            raise TypeError("RobinOps requires a score strategy")


@runtime_checkable
class RobinMetric(NativeHeaderProvider, Protocol[PrIn, Q, D, I, CD, FD]):
    def bind_robin(self, primitive: PrIn, arithmetic: Arithmetic) -> RobinOps[Q, D, I, CD, FD]: ...


_BIND_LOCK = RLock()


def bind_robin_metric(primitive, metric, arithmetic):
    """Bind each primitive and Robin metric pair once, including concurrent first binds."""
    if not isinstance(metric, RobinMetric) or not callable(metric.bind_robin):
        raise TypeError("Robin radius requires a metric with bind_robin or explicit RobinOps")
    with _BIND_LOCK:
        return _bind_robin_metric(primitive, metric, arithmetic)


@lru_cache(maxsize=None)
def _bind_robin_metric(primitive, metric, arithmetic):
    ops = metric.bind_robin(primitive, arithmetic)
    if not isinstance(ops, RobinOps):
        raise TypeError("Robin radius requires a RobinOps record")
    native = resolve_native_headers(metric)
    if native is None or native == ops.native:
        return ops
    return replace(ops, native=merge_native_headers(ops.native, native))


@dataclass(frozen=True)
class ConeGeometry(Generic[FD]):
    angles: WarpFunction[[FD, int], wp.vec2]
    axis: WarpFunction[[FD, int], wp.vec3]
    radius: WarpFunction[[FD, int], float]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.angles)
        as_warp_function(self.axis)
        as_warp_function(self.radius)


@dataclass(frozen=True)
class PlanarCurve(Generic[FD]):
    """Planar line elements with cone metadata for node refinement."""
    cone: ConeGeometry[FD]

    def __post_init__(self):
        if not isinstance(self.cone, ConeGeometry):
            raise TypeError("PlanarCurve requires a ConeGeometry")


@dataclass(frozen=True)
class FlatSurfaceAssembly:
    """Metric-owned native templates to instantiate with the geometry policies.

    The node template takes the embedded query, in the same frame as its boxes
    and cones. The leaf template takes the query in the face's coordinate frame.
    Its native policy loads the face and supplies ``height<A>(query, face, core,
    slot)``, ``closest_score(A{}, query, face)`` and ``farthest_score<A>(query,
    face)`` for arithmetic policy ``A``. Height is the unsigned distance to
    the supporting plane. Specializers declare the headers for their policies.
    """
    range_leaf: str
    node_visit: str
    arithmetic: Arithmetic


class FlatSurfaceSpecializer(Protocol[P, D, CD, FD]):
    def __call__(self, assembly: FlatSurfaceAssembly,
                 ) -> tuple[WarpFunction[[wp.vec3, DeviceTree, D, CD, FD, CoefficientMeta, int,
                                          wp.vec3, wp.vec3, float], tuple[float, float, bool, bool]],
                            WarpFunction[[P, D, CD, CoefficientMeta, int, int, float], float]]: ...


@dataclass(frozen=True)
class FlatSurface(Generic[P, D, CD, FD]):
    """Flat faces that can specialize a metric's templates for their layout."""
    specialize: FlatSurfaceSpecializer[P, D, CD, FD]
    native: NativeHeaders | None = None

    def __post_init__(self):
        if not callable(self.specialize):
            raise TypeError("FlatSurface.specialize must be callable")
        resolve_native_headers(self)


@dataclass(frozen=True)
class RobinGeometryOps(Generic[D, I, P, CD, FD]):
    core_type: WarpType[CD]
    feature_type: WarpType[FD]
    vertex_count: int
    load_face: WarpFunction[[D, int], I]
    vertex: WarpFunction[[I, int], P]
    normal: WarpFunction[[CD, int], P]
    model: PlanarCurve[FD] | FlatSurface[P, D, CD, FD]
    references: FeatureReferences[FD]
    feature_points: WarpFunction[[FD, int], tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]]
    native: NativeHeaders | None = None

    def __post_init__(self):
        if not isinstance(self.model, (PlanarCurve, FlatSurface)):
            raise TypeError("RobinGeometryOps.model must be PlanarCurve or FlatSurface")
        if type(self.vertex_count) is not int or self.vertex_count < 1:
            raise TypeError("RobinGeometryOps.vertex_count must be a positive integer")
        _validate_references(self.references)
        resolve_native_headers(self)
        as_warp_function(self.load_face)
        as_warp_function(self.vertex)
        as_warp_function(self.normal)
        as_warp_function(self.feature_points)


@runtime_checkable
class _HasRobinGeometry(Protocol):
    @property
    def robin_geometry(self) -> RobinGeometryOps[Any, Any, Any, Any, Any]: ...


ROBIN_GEOMETRY = Capability(_HasRobinGeometry, lambda provider: provider.robin_geometry, RobinGeometryOps)


@runtime_checkable
class RobinGeometryDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P, CD, FD]):
    @property
    def robin_geometry(self) -> RobinGeometryOps[D, I, P, CD, FD]: ...


class RobinGeometryPrimitive(PrimitiveSpec[H, D, I, P], RobinGeometryDevicePrimitive[D, I, P, CD, FD],
                       Protocol[H, D, I, P, CD, FD]):
    """Host-packable provider of robin geometry operations."""


_SURFACE_HEADERS = package_headers(
    "metrics", "surface_robin.h", dependencies=(
        "geometry/native/box_distance.h", "geometry/native/rounding.h",
        "geometry/native/scalars.h",
        "geometry/native/cone_height.h",
    ),
).merged(FP32.native)
_CONE_HEADERS = package_headers("geometry", "cone_height.h")
_CURVE_HEADERS = package_headers(
    "metrics", "curve_robin.h", dependencies=("geometry/native/box_distance.h", "geometry/native/rounding.h"),
).merged(FP32.native)

_FEATURE_HEADERS = package_headers("metrics", "feature.h").merged(SEGMENT_DISTANCE_HEADERS)


@lru_cache(maxsize=None)
def bind_euclidean_robin(primitive, nearest, geometry, arithmetic: Arithmetic):
    """Compose Euclidean score conversions with the declared flat geometry."""
    from sengi.metrics.nearest import MetricOps

    if not isinstance(nearest, MetricOps):
        raise TypeError("Euclidean Robin bounds require MetricOps")
    space = primitive.space
    space_native = resolve_native_headers(space)
    geometry_native = resolve_native_headers(geometry)
    nearest_native = resolve_native_headers(nearest)
    Vec, embed_point = space.point_type, space.embed_point

    @wp.func
    def valid(query: Vec):
        return wp.isfinite(query)

    @wp.func
    def node_bound(query: Vec, lower: wp.vec3, upper: wp.vec3, coefficients: wp.vec2):
        return wp.static(nearest.node_bound)(query, lower, upper)

    @wp.func_native(f"""
        return bvh::robin_feature_score<{arithmetic.native_type}>(point, a, b, n0, n1);
    """)
    def score_feature(point: wp.vec3, a: wp.vec3, b: wp.vec3, n0: wp.vec3, n1: wp.vec3) -> float: ...

    @wp.func
    def feature_bound(query: Vec, a: wp.vec3, b: wp.vec3, n0: wp.vec3, n1: wp.vec3):
        return score_feature(wp.static(embed_point)(query), a, b, n0, n1)

    model = geometry.model
    coarse = CoarseNode(as_warp_function(node_bound), nearest_native)
    if isinstance(model, PlanarCurve):
        if Vec is not wp.vec2 or geometry.vertex_count != 2:
            raise TypeError("PlanarCurve requires 2D points and two vertices per element")
        node, leaf = _planar_curve_robin(geometry, primitive, nearest, coarse, model.cone, arithmetic)
    else:
        if Vec is not wp.vec3 or geometry.vertex_count < 3:
            raise TypeError("FlatSurface requires 3D points and at least three vertices per face")
        native = merge_native_headers(resolve_native_headers(model), _SURFACE_HEADERS)
        visit, bound_range = model.specialize(FlatSurfaceAssembly(
            "bvh::flat_face_robin_leaf", "bvh::surface_robin_node", arithmetic))
        as_warp_function(visit)
        Geometry, Core, Feature = primitive.data_type, geometry.core_type, geometry.feature_type

        @wp.func
        def visit_embedded(query: Vec, tree: DeviceTree, geometry: Geometry, core: Core,
                           feature: Feature, meta: CoefficientMeta, node: int,
                           lower: wp.vec3, upper: wp.vec3, best: float):
            return wp.static(visit)(wp.static(embed_point)(query), tree, geometry, core,
                                    feature, meta, node, lower, upper, best)

        node = ResumableFusedNode(visit_embedded, coarse, native=merge_native_headers(native, space_native))
        leaf = RangeLeaf(bound_range, native)

    feature = GeometryFeature(feature_bound, geometry.feature_points,
                              merge_native_headers(_FEATURE_HEADERS, geometry_native, space_native))
    return RobinOps(Vec, space.point_shape, geometry.core_type, geometry.feature_type, geometry.references,
                    valid, node, leaf, feature,
                    ConvertedScores(nearest.to_score, nearest.to_distance, nearest_native))

def _planar_curve_robin(geometry, primitive, nearest, coarse, cone, arithmetic):
    node_bound, evaluate_item = coarse.bound, nearest.evaluate_item
    embed_point = primitive.space.embed_point
    Geometry, Core, Feature = primitive.data_type, geometry.core_type, geometry.feature_type
    load, vertex = geometry.load_face, geometry.vertex
    cone_angles, cone_axis, cone_radius = cone.angles, cone.axis, cone.radius

    @wp.func_native("return bvh::cone_height(relative_lower, relative_upper, extent, axis, angles, radius);")
    def cone_height(relative_lower: wp.vec3, relative_upper: wp.vec3, extent: wp.vec3,
                    axis: wp.vec3, angles: wp.vec2, radius: float) -> float: ...

    @wp.func
    def visit_node(query: wp.vec2, tree: DeviceTree, geometry: Geometry, core: Core,
                   feature: Feature, meta: CoefficientMeta, node: int,
                   lower: wp.vec3, upper: wp.vec3, best: float):
        bounds = meta.node_bounds[node]
        box2 = node_bound(query, lower, upper, bounds)
        if box2 > best:
            return box2, best, False, False
        coefficient = bounds[1]
        angles = wp.static(cone_angles)(feature, node)
        if angles[0] < 0.0:
            return box2, best, False, coefficient > 0.0
        if angles[1] <= 0.0 or wp.isinf(coefficient):
            return box2, best, False, True
        point = wp.static(embed_point)(query)
        relative_lower, relative_upper = lower - point, upper - point
        h = cone_height(relative_lower, relative_upper, .5*(upper-lower),
                        wp.static(cone_axis)(feature, node), angles, wp.static(cone_radius)(feature, node))
        if not (h > 0.0 and wp.isfinite(h)):
            return box2, best, False, True
        if coefficient == 0.0 or 5.4*h > coefficient*best:
            return box2, best, False, False
        far = wp.max(wp.abs(relative_lower), wp.abs(relative_upper))
        far2 = wp.dot(far, far)*1.000002
        stationary2 = 2.0*(h/coefficient)*0.999999
        distance2 = wp.clamp(stationary2, box2, far2)
        if not (distance2 > 0.0 and wp.isfinite(stationary2)):
            return box2, best, True, True
        # Limit the lower-bound exponent before exp can overflow. The power
        # and the inward score rounding both stay below the true objective.
        exponent = wp.min(80.0, (stationary2/distance2)*0.999999)
        bound = (distance2*0.999996)*wp.exp(exponent)
        score = wp.max(box2, bound)
        # A positive cone height excludes opposite signs at every feature.
        return score, best, True, score < wp.inf

    @wp.func_native(f"return bvh::curve_robin<{arithmetic.native_type}>(query, a, b, coefficient, best);")
    def witness(query: wp.vec2, a: wp.vec2, b: wp.vec2,
                coefficient: float, best: float) -> float: ...

    @wp.func
    def bound_range(query: wp.vec2, geometry: Geometry, core: Core, meta: CoefficientMeta,
                    offset: int, count: int, limit: float):
        best = limit
        for slot in range(offset, offset + count):
            coefficient = meta.primitive_bounds[slot][1]
            if coefficient > 0.0:
                item = wp.static(load)(geometry, slot)
                if wp.isinf(coefficient):
                    _, score = wp.static(evaluate_item)(query, item, wp.inf)
                    if not (score >= 0.0):
                        return quiet_nan()
                    best = wp.min(best, score)
                else:
                    best = wp.static(witness)(query, wp.static(vertex)(item, 0),
                                              wp.static(vertex)(item, 1),
                                              coefficient, best)
        return best

    return (
        ResumableFusedNode(as_warp_function(visit_node), coarse,
                          native=merge_native_headers(_CONE_HEADERS, resolve_native_headers(cone), coarse.native,
                                                      resolve_native_headers(primitive.space))),
        RangeLeaf(as_warp_function(bound_range), merge_native_headers(
            resolve_native_headers(geometry), resolve_native_headers(nearest), _CURVE_HEADERS, NAN_HEADERS)),
    )

