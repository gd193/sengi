"""Boundary queries consume declared readers for a distinct planar feature layout."""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from sengi.warp.contracts import CapabilityFamily
import warp as wp

from sengi import bvh, queries
from sengi.boundary.data import BoundaryPreparationOps, FeatureSchema, PredicateFeatures
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.robin import prepare_robin
from sengi.geometry.space import Space2
from sengi.bvh.device_tree import DeviceTree
from sengi.metrics.nearest import AdjacentNormalOps, Silhouette, projected_euclidean
from sengi.metrics.robin import CoarseNode, CoefficientMeta, DataFeature, ItemLeaf, RobinOps
from sengi.warp.contracts import warp_struct


@wp.struct
class Site:
    position: wp.vec2


class SiteArrays(NamedTuple):
    positions: jax.Array


@warp_struct
class Sites:
    positions: wp.array(dtype=wp.vec2)


@wp.func
def load_site(data: Sites, slot: int):
    item = Site()
    item.position = data.positions[slot]
    return item


@wp.func
def site_bounds(item: Site):
    point = wp.vec3(item.position[0], item.position[1], 0.)
    return point, point


@wp.func
def site_projection(query: wp.vec2, item: Site):
    return item.position


@dataclass(frozen=True)
class PlanarSites:
    native = None
    space = Space2()
    data_type = Sites
    item_type = Site
    load = load_site
    bounds_of_item = site_bounds
    euclidean = CapabilityFamily(lambda arithmetic, space=space: projected_euclidean(space, Sites, load_site, site_projection, arithmetic=arithmetic))

    def bounds(self, data):
        positions = np.asarray(data.positions)
        return positions, positions

    def pack(self, data, ids):
        return SiteArrays(data.positions[ids])


class FeatureArrays(NamedTuple):
    coordinates: jax.Array
    starts: jax.Array
    lengths: jax.Array
    references: jax.Array


@warp_struct
class Features:
    coordinates: wp.array(dtype=wp.vec2)
    starts: wp.array(dtype=int)
    lengths: wp.array(dtype=int)
    references: wp.array(dtype=int)


@wp.func
def load_feature(data: Features, slot: int):
    item = Site()
    item.position = data.coordinates[data.references[slot]]
    return item


@wp.func
def normal_sides(item: Site):
    point = wp.vec3(item.position[0], item.position[1], 0.)
    return point, wp.vec3(0., 1., 0.), wp.vec3(0., -1., 0.)


@wp.func
def offset_at(features: Features, node: int):
    return features.starts[node]


@wp.func
def count_at(features: Features, node: int):
    return features.lengths[node]


@wp.func
def reference_at(features: Features, slot: int):
    return features.references[slot]


@wp.func
def feature_arrays(features: Features):
    return features.starts, features.lengths, features.references


@dataclass(frozen=True)
class SiteFeatures:
    native = None
    space = Space2()
    data_type = Features
    item_type = Site
    load = load_feature
    bounds_of_item = site_bounds
    euclidean = CapabilityFamily(lambda arithmetic, space=space: projected_euclidean(space, Features, load_feature, site_projection, arithmetic=arithmetic))
    adjacent_normals = AdjacentNormalOps(normal_sides)


_SCHEMA = FeatureSchema(lambda data: data.starts, lambda data: data.lengths, lambda data: data.references,
                        offset_at, count_at, reference_at, feature_arrays)


def _build_features(core, tree, geometry):
    return FeatureArrays(geometry.positions, tree.node_leaf_offset, tree.node_leaf_count,
                         jnp.arange(len(geometry.positions), dtype=jnp.int32))


_PREPARATION = BoundaryPreparationOps(lambda source: source, lambda core, source, tree, packed: packed)
_FEATURES = PredicateFeatures(_build_features, bvh.IndexSpec(SiteFeatures()), _SCHEMA, predicate=Silhouette())


def _prepare(builder):
    source = SiteArrays(jnp.array([[3., 0.], [-2., 0.]], dtype=jnp.float32))
    index = bvh.build(PlanarSites(), source, builder=builder, config=bvh.Config(leaf_size_threshold=1))
    boundary = prepare_boundary(index, source, preparation=_PREPARATION, features=_FEATURES)
    return index, boundary


def test_planar_silhouette_uses_foreign_feature_layout():
    index, boundary = _prepare("lbvh")
    silhouette = jax.jit(queries.silhouette.bind(index.spec, features=_FEATURES))
    point, distance, feature_id, status = silhouette(boundary, jnp.array([3., 1.]), 1.)
    np.testing.assert_array_equal(point, [3., 0.])
    np.testing.assert_array_equal([distance, feature_id, status], [1., 1., 1.])
    star = jax.jit(queries.star_radius.bind(index.spec, features=_FEATURES))
    np.testing.assert_array_equal(star(boundary, jnp.array([-2., 3.]), 4.), [3., 1.])


@wp.func
def _valid(query: wp.vec2):
    return wp.isfinite(query)


@wp.func
def _node(query: wp.vec2, lower: wp.vec3, upper: wp.vec3, coefficients: wp.vec2):
    return 0.


@wp.func
def _leaf(query: wp.vec2, item: Site, coefficient: float):
    return wp.inf


@wp.func
def _feature(query: wp.vec2, tree: DeviceTree, geometry: Sites, core: Sites,
             features: Features, coefficients: CoefficientMeta, node: int, ref: int):
    return wp.length(query - features.coordinates[ref])


def test_planar_robin_uses_foreign_feature_layout():
    index, boundary = _prepare("sah")
    policy = RobinOps(wp.vec2, (2,), Sites, Features, _SCHEMA, _valid, CoarseNode(_node),
                      ItemLeaf(_leaf), DataFeature(_feature))
    query = jax.jit(queries.robin_radius.bind(index.spec, policy=policy))
    metadata = prepare_robin(boundary, minimum=0.)
    points = jnp.array([[3., 1.], [-2., 3.]], dtype=jnp.float32)
    radii, status = query(metadata, points, 4.)
    np.testing.assert_array_equal(radii, [1., 3.])
    np.testing.assert_array_equal(status, [1, 1])
