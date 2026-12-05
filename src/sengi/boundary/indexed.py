"""Shared operations for indexed boundaries with vertex or edge silhouettes."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Generic, Protocol, TypeVar

import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
import warp as wp

from sengi.boundary.data import BoundaryCore, BoundaryCoreData, FeatureSchema, SilhouetteData, SilhouetteMeta
from sengi.metrics.robin import CoefficientMeta, ConeGeometry, FlatSurfaceAssembly
from sengi.metrics.nearest import AdjacentNormalOps, EndpointOps, EuclideanOps, point_euclidean, projected_euclidean
from sengi.warp.contracts import CapabilityFamily, SpaceSpec, WarpFunction, WarpType, as_warp_function, warp_struct
from sengi.warp.arrays import array_reader
from sengi.util.headers import package_headers, resolve_native_headers
from sengi.bvh.device_tree import DeviceTree, TreeData


_read_index = array_reader(wp.int32)
_read_vector = array_reader(wp.vec3)


class IndexedBoundaryArrays(Protocol):
    """Host vertices and connectivity used to prepare indexed boundary metadata."""

    @property
    def vertices(self) -> ArrayLike: ...

    @property
    def indices(self) -> ArrayLike: ...


def indexed_facets(data: IndexedBoundaryArrays, count, dimension, arity):
    vertices, indices = np.asarray(data.vertices), np.asarray(data.indices)
    if count and not len(indices):
        raise ValueError("boundary queries require source geometry with indexed connectivity")
    if vertices.shape[1:] != (dimension,) or indices.shape != (count, arity):
        raise ValueError("indexed boundary arrays have incompatible shapes")
    return vertices[indices]


def indexed_core(vertices, indices, normal, measure, features):
    if (not np.isfinite(normal).all() or not np.isfinite(measure).all()
            or np.any(measure > np.finfo(np.float32).max)):
        raise ValueError("boundary normals and measures must be finite float32")
    _, counts = np.unique(features, axis=0, return_counts=True)
    closed = int(np.all(counts == 2) and np.all(measure > 0))
    return BoundaryCoreData(vertices, indices, np.array([closed], np.int32),
                            normal.astype(np.float32), measure.astype(np.float32))


@wp.func
def closed(meta: BoundaryCore):
    if meta.closed.shape[0] != 1:
        return False
    return meta.closed[0] != 0


def indexed_silhouette(core, tree, feature_keys):
    vertices, indices, normals = (np.asarray(v) for v in
        (core.vertices, core.indices, core.primitive_normal))
    if np.any(np.asarray(core.primitive_measure) <= 0):
        raise ValueError("silhouettes require non-degenerate boundary elements")
    adjacent = {}
    for primitive, face in enumerate(indices):
        for key in feature_keys(face):
            adjacent.setdefault(key, []).append(primitive)
    features, owners = [], {}
    for key, incident in adjacent.items():
        if len(incident) > 2:
            raise ValueError("silhouettes require manifold boundary connectivity")
        index = len(features)
        n0 = normals[incident[0]]
        n1 = normals[incident[1]] if len(incident) == 2 else -n0
        features.append((vertices[key[0]], vertices[key[-1]], n0, n1))
        for primitive in incident:
            owners.setdefault(primitive, []).append(index)
    values = np.asarray(features, np.float32).reshape(-1, 4, 3)
    left, right, offset, count, ids = map(np.asarray,
        (tree.node_left, tree.node_right, tree.node_leaf_offset, tree.node_leaf_count, tree.prim_ids))
    n = len(left)
    node_offset, node_count = np.zeros(n, np.int32), np.zeros(n, np.int32)
    axis, angles = np.zeros((n, 3), np.float32), np.tile(np.array([-1., 0.], np.float32), (n, 1))
    radii = np.zeros(n, np.float32)
    references, contained, post = [], [set() for _ in range(n)], []
    pending = [(0, False)] if n else []
    while pending:
        node, done = pending.pop()
        if done:
            post.append(node)
        else:
            pending.append((node, True))
            if left[node] >= 0:
                pending.extend(((int(left[node]), False), (int(right[node]), False)))
    lo, hi = np.asarray(tree.node_lower, np.float64), np.asarray(tree.node_upper, np.float64)
    for node in post:
        if left[node] < 0:
            contained[node] = {feature for primitive in ids[offset[node]:offset[node]+count[node]]
                               for feature in owners.get(int(primitive), ())}
            node_offset[node], node_count[node] = len(references), len(contained[node])
            references.extend(sorted(contained[node]))
        else:
            contained[node] = contained[left[node]] | contained[right[node]]
        if not contained[node]:
            continue
        ns = values[sorted(contained[node]), 2:].reshape(-1, 3).astype(np.float64)
        average = ns.sum(axis=0)
        length = np.linalg.norm(average)
        angles[node] = [1., 0.]
        if length > 1e-12:
            direction = (average/length).astype(np.float32)
            alpha = np.arctan2(np.linalg.norm(np.cross(ns, direction), axis=1), ns @ direction).max()
            alpha = np.nextafter(np.float32(alpha), np.float32(np.inf))
            axis[node] = direction
            if alpha < np.pi/2:
                angles[node] = (np.nextafter(np.float32(np.sin(alpha)), np.float32(np.inf)),
                                np.nextafter(np.float32(np.cos(alpha)), np.float32(-np.inf)))
        radii[node] = np.nextafter(np.float32(.5*np.linalg.norm(hi[node]-lo[node])), np.float32(np.inf))
    arrays = (*(values[:, i] for i in range(4)), np.asarray(references, np.int32),
              node_offset, node_count, axis, angles, radii)
    return SilhouetteData(*(jnp.asarray(v) for v in arrays))


_SEGMENT_DISTANCE_HEADERS = package_headers("geometry", "segment_distance.h")


P = TypeVar("P")
H = TypeVar("H")


@warp_struct
class SilhouetteFeature:
    index: wp.int32
    data: SilhouetteMeta


@dataclass(frozen=True)
class _FeatureBinding(Generic[P]):
    item_type: WarpType[SilhouetteFeature]
    load: WarpFunction[[SilhouetteMeta, int], SilhouetteFeature]
    bounds_of_item: WarpFunction[[SilhouetteFeature], tuple[wp.vec3, wp.vec3]]
    euclidean: CapabilityFamily[EuclideanOps[SilhouetteMeta, SilhouetteFeature, P, P]]
    endpoints: EndpointOps[SilhouetteFeature, P]
    adjacent_normals: AdjacentNormalOps[SilhouetteFeature]


@lru_cache(maxsize=None)
def _bind_feature(space: SpaceSpec[P], edge_feature: bool) -> _FeatureBinding[P]:
    Vec, project_point = space.point_type, space.project_point

    @wp.func
    def load(data: SilhouetteMeta, slot: int):
        value = SilhouetteFeature()
        value.index = _read_index(data.feature_refs, slot)
        value.data = data
        return value

    @wp.func
    def endpoints(item: SilhouetteFeature):
        a = wp.static(project_point)(_read_vector(item.data.feature_a, item.index))
        if wp.static(edge_feature):
            return a, wp.static(project_point)(_read_vector(item.data.feature_b, item.index))
        else:
            return a, a

    @wp.func
    def bounds(item: SilhouetteFeature):
        a = _read_vector(item.data.feature_a, item.index)
        b = a
        if wp.static(edge_feature):
            b = _read_vector(item.data.feature_b, item.index)
        return wp.min(a, b), wp.max(a, b)

    def euclidean(arithmetic):
        if edge_feature:
            @wp.func_native(f"return bvh::closest_segment<{arithmetic.native_type}>(query, a, b);")
            def project(query: Vec, a: Vec, b: Vec) -> Vec: ...

            @wp.func
            def closest(query: Vec, item: SilhouetteFeature):
                a, b = endpoints(item)
                return project(query, a, b)

            return projected_euclidean(space, SilhouetteMeta, load, closest, arithmetic=arithmetic,
                                       native=_SEGMENT_DISTANCE_HEADERS)
        @wp.func
        def point(query: Vec, item: SilhouetteFeature):
            position, _ = endpoints(item)
            return position

        return point_euclidean(space, SilhouetteMeta, load, point, bounds, arithmetic=arithmetic)

    @wp.func
    def sides(item: SilhouetteFeature):
        return (_read_vector(item.data.feature_a, item.index), _read_vector(item.data.feature_n0, item.index),
                _read_vector(item.data.feature_n1, item.index))

    return _FeatureBinding(SilhouetteFeature, as_warp_function(load), as_warp_function(bounds),
                           CapabilityFamily(euclidean),
                           EndpointOps(as_warp_function(endpoints), resolve_native_headers(space)),
                           AdjacentNormalOps(as_warp_function(sides)))


@dataclass(frozen=True)
class _FeaturePrimitive(Generic[P]):
    space: SpaceSpec[P]
    native = None
    data_type = SilhouetteMeta

    @property
    def _binding(self) -> _FeatureBinding[P]:
        raise NotImplementedError

    @property
    def item_type(self) -> WarpType[SilhouetteFeature]:
        return self._binding.item_type

    @property
    def load(self) -> WarpFunction[[SilhouetteMeta, int], SilhouetteFeature]:
        return self._binding.load

    @property
    def bounds_of_item(self) -> WarpFunction[[SilhouetteFeature], tuple[wp.vec3, wp.vec3]]:
        return self._binding.bounds_of_item

    @property
    def euclidean(self) -> CapabilityFamily[EuclideanOps[SilhouetteMeta, SilhouetteFeature, P, P]]:
        return self._binding.euclidean

    @property
    def endpoints(self) -> EndpointOps[SilhouetteFeature, P]:
        return self._binding.endpoints

    @property
    def adjacent_normals(self) -> AdjacentNormalOps[SilhouetteFeature]:
        return self._binding.adjacent_normals


@dataclass(frozen=True)
class VertexFeatures(_FeaturePrimitive[wp.vec2]):
    @property
    def _binding(self) -> _FeatureBinding[wp.vec2]:
        return _bind_feature(self.space, False)


@dataclass(frozen=True)
class EdgeFeatures(_FeaturePrimitive[wp.vec3]):
    @property
    def _binding(self) -> _FeatureBinding[wp.vec3]:
        return _bind_feature(self.space, True)


@wp.func
def feature_offset(meta: SilhouetteMeta, node: int) -> int:
    return _read_index(meta.node_feature_offset, node)


@wp.func
def feature_count(meta: SilhouetteMeta, node: int) -> int:
    return _read_index(meta.node_feature_count, node)


@wp.func
def feature_reference(meta: SilhouetteMeta, slot: int) -> int:
    return _read_index(meta.feature_refs, slot)


@wp.func
def feature_arrays(meta: SilhouetteMeta):
    return meta.node_feature_offset, meta.node_feature_count, meta.feature_refs


INDEXED_FEATURE_SCHEMA = FeatureSchema(
    lambda meta: meta.node_feature_offset, lambda meta: meta.node_feature_count, lambda meta: meta.feature_refs,
    as_warp_function(feature_offset), as_warp_function(feature_count), as_warp_function(feature_reference),
    as_warp_function(feature_arrays),
)


@dataclass(frozen=True)
class Connectivity(Generic[H]):
    source_vertices: Callable[[H], ArrayLike]
    source_indices: Callable[[H], ArrayLike]
    packed_vertices: Callable[[H], ArrayLike]
    packed_indices: Callable[[H], ArrayLike]


def indexed_core_packer(connectivity: Connectivity[H]) -> Callable[[BoundaryCoreData, H, TreeData, H], BoundaryCoreData]:
    """Pack source-order metadata, preserving shared indexed arrays by identity."""
    def pack(core: BoundaryCoreData, source: H, tree: TreeData, geometry: H) -> BoundaryCoreData:
        ids = tree.prim_ids
        indices = (connectivity.packed_indices(geometry) if core.indices is connectivity.source_indices(source)
                   else jnp.asarray(core.indices)[ids])
        vertices = (connectivity.packed_vertices(geometry) if core.vertices is connectivity.source_vertices(source)
                    else jnp.asarray(core.vertices))
        return BoundaryCoreData(vertices, indices, jnp.asarray(core.closed),
                                jnp.asarray(core.primitive_normal)[ids],
                                jnp.asarray(core.primitive_measure)[ids])

    return pack


@wp.func
def feature_points(meta: SilhouetteMeta, index: int):
    return (_read_vector(meta.feature_a, index), _read_vector(meta.feature_b, index),
            _read_vector(meta.feature_n0, index), _read_vector(meta.feature_n1, index))


@wp.func
def cone_angles(meta: SilhouetteMeta, node: int) -> wp.vec2:
    return meta.node_cone_sin_cos[node]


@wp.func
def cone_axis(meta: SilhouetteMeta, node: int) -> wp.vec3:
    return meta.node_cone_axis[node]


@wp.func
def cone_radius(meta: SilhouetteMeta, node: int) -> float:
    return meta.node_cone_radius[node]


INDEXED_CONE = ConeGeometry(as_warp_function(cone_angles), as_warp_function(cone_axis),
                            as_warp_function(cone_radius))


def specialize_indexed_surface(assembly: FlatSurfaceAssembly, geometry, policy: str):
    """Instantiate a flat face policy with the shared indexed cone schema."""
    Geometry = geometry

    @wp.func_native(f"return {assembly.range_leaf}<{assembly.arithmetic.native_type}, {policy}>(query, geometry, core, coefficients, offset, count, best);")
    def leaf_with_data(query: wp.vec3, geometry: Geometry, core: BoundaryCore,
                       coefficients: CoefficientMeta, offset: int, count: int, best: float) -> float: ...

    @wp.func_native(f"{assembly.node_visit}<bvh::IndexedConeGeometry>(query, feature, meta, node, lower, upper, best, score, bound, skip, accepted);")
    def visit_values(query: wp.vec3, tree: DeviceTree, geometry: Geometry, core: BoundaryCore,
                     feature: SilhouetteMeta, meta: CoefficientMeta, node: int,
                     lower: wp.vec3, upper: wp.vec3, best: float, score: wp.ref[float], bound: wp.ref[float],
                     skip: wp.ref[bool], accepted: wp.ref[bool]): ...

    @wp.func
    def visit(query: wp.vec3, tree: DeviceTree, geometry: Geometry, core: BoundaryCore,
              feature: SilhouetteMeta, meta: CoefficientMeta, node: int,
              lower: wp.vec3, upper: wp.vec3, best: float):
        score, bound, skip, accepted = float(0.0), float(best), bool(False), bool(False)
        visit_values(query, tree, geometry, core, feature, meta, node, lower, upper, best, score, bound, skip, accepted)
        return score, bound, skip, accepted
    return as_warp_function(visit), as_warp_function(leaf_with_data)



def cyclic_edge_keys(face):
    """Undirected external edges of a cyclic indexed polygon."""
    return (tuple(sorted((face[i], face[(i + 1) % len(face)]))) for i in range(len(face)))


@wp.func
def indexed_normal(core: BoundaryCore, slot: int) -> wp.vec3:
    value = _read_vector(core.primitive_normal, slot)
    return value


def indexed_measure_weights(core: BoundaryCoreData) -> ArrayLike:
    return core.primitive_measure
