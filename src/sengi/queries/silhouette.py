"""Bounded closest silhouette with box-support cone pruning."""
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Generic, TypeVar

import jax.numpy as jnp
import warp as wp

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.boundary.data import SILHOUETTE_FEATURES, ConeFeatures, ConePredicateFeatures, PredicateFeatures
from sengi.warp.contracts import resolve_capability
from sengi.metrics.nearest import MetricOps, NodeFilter
from sengi.metrics.specialization import bind_metric, bind_predicate, resolve_metric
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY, IndexSchema
from sengi.bvh.index import IndexData, IndexSpec
from sengi.warp.launch import BoundQuery, cache_query
from sengi.util.headers import (
    NativeHeaders, merge_native_headers, query_build_options, resolve_native_headers,
)


H = TypeVar("H")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
P = TypeVar("P")
Q = TypeVar("Q")
CH = TypeVar("CH")
FH = TypeVar("FH")
FD = TypeVar("FD")
FI = TypeVar("FI")


@dataclass(frozen=True)
class _SilhouetteMetric:
    ops: MetricOps[Any, Any, Any, Any, Any]
    visibility: object
    feature_native: NativeHeaders | None

    @property
    def native(self):
        return self.feature_native if self.visibility is None else None

    @lru_cache(maxsize=None)
    def bind(self, primitive, arithmetic):
        ops = self.ops
        visibility = self.visibility
        if visibility is None:
            return replace(ops, item_cull=())
        if not ops.viewpoint:
            raise TypeError("silhouette metrics must supply a viewpoint")
        Query, Meta = ops.query_type, primitive.data_type
        viewpoint = ops.viewpoint[0].project

        @wp.func
        def visible(query: Query, tree: DeviceTree, meta: Meta, node: int):
            return wp.static(visibility)(wp.static(viewpoint)(query), tree, meta, node)

        headers = merge_native_headers(self.feature_native, resolve_native_headers(ops.viewpoint[0]))
        return replace(ops, node_filters=(*ops.node_filters, NodeFilter(visible, headers)), item_cull=())


@dataclass(frozen=True)
class SilhouetteQuery(BoundQuery, Generic[H, D, ItemT, P, Q, CH, FH, FD, FI]):
    query: object
    schema: object

    def __call__(self, boundary, queries, max_distance=jnp.inf, *, order=None):
        tree, geometry = boundary.data
        tree.validate_geometry(geometry, self.primitive)
        meta = boundary.silhouette
        if meta is None:
            raise ValueError("build boundary silhouette metadata before querying")
        feature_tree = replace(tree, node_leaf_offset=self.schema.offsets(meta),
            node_leaf_count=self.schema.counts(meta), prim_ids=self.schema.references(meta),
            schema=IndexSchema(IndexSpec(self.query.primitive), type(meta)))
        return self.query(IndexData(feature_tree, meta), queries, max_distance, order=order)


def bind(spec, metric=None, *, arithmetic: Arithmetic = FP32, features=None, predicate=None, stack_capacity=STACK_CAPACITY, block_dim=64):
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive

    metric = resolve_metric(metric, None, None, "silhouette.bind")
    features = resolve_capability(primitive, SILHOUETTE_FEATURES, features, arithmetic=arithmetic)
    visibility = None
    if predicate is None:
        if isinstance(features, (PredicateFeatures, ConePredicateFeatures)):
            predicate = features.predicate
        # A cone may reject a node only if no feature in it can pass the
        # predicate declared with that cone. An override has no such guarantee.
        if isinstance(features, ConeFeatures):
            visibility = features.visibility
    feature = features.feature_spec.primitive
    ops = bind_metric(feature, metric, arithmetic)
    predicate = bind_predicate(feature, predicate, ops, arithmetic)
    return _make_silhouette(primitive, arithmetic, ops, features, predicate, visibility, stack_capacity, block_dim)


@cache_query
def _make_silhouette(primitive, arithmetic, ops, features, predicate, visibility, stack_capacity, block_dim):
    from sengi.queries.nearest import bind as bind_nearest

    feature = features.feature_spec.primitive
    metric = _SilhouetteMetric(ops, visibility, resolve_native_headers(features))
    query = bind_nearest(features.feature_spec, metric, predicate=predicate, arithmetic=arithmetic,
                         stack_capacity=stack_capacity, block_dim=block_dim, cache_bounds=False,
                         packed_nodes=False, group_leaves=False)
    nearest = query.device
    Query, Meta = query.ops.query_type, feature.data_type

    arrays = features.schema.arrays

    @wp.func
    def device(point: Query, cap: float, tree: DeviceTree, meta: Meta):
        offset, count, refs = wp.static(arrays)(meta)
        feature_tree = DeviceTree(tree.node_lower, tree.node_upper, tree.node_left, tree.node_right,
                                 offset, count, refs,
                                 tree.packed_nodes)
        return wp.static(nearest)(point, cap, feature_tree, meta)

    build = query.build_options
    if features.schema.native is not None:
        build = query_build_options(features.schema, base=build)
    return SilhouetteQuery(primitive, block_dim, query, features.schema, device=device,
                           build_options=build,
                           components=(*query.components, ("visibility", "cone" if visibility is not None else "unfiltered")))
