"""Closed-box classification from exact region and point queries."""

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import warp as wp

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.jax.ffi import flatten_vector_queries
from sengi.warp.launch import ArrayQuery, bind_query, cache_query
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.traversal.abi import TRAVERSAL_ABI
from sengi.queries.classification import bind as bind_classification
from sengi.bvh.index import IndexSpec
from sengi.boundary.classification import CLASSIFICATION, ClassificationDevicePrimitive, ClassificationPrimitive
from sengi.warp.contracts import resolve_capability

from sengi.queries.region import REGION, RegionDevicePrimitive, RegionIntersectionPolicy, RegionPrimitive, bind as bind_region

HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
HostMetaT = TypeVar("HostMetaT")
MetaT = TypeVar("MetaT")



class RegionClassificationDevicePrimitive(
    RegionDevicePrimitive[DeviceDataT, ItemT, PointT],
    ClassificationDevicePrimitive[DeviceDataT, ItemT, PointT, MetaT],
    Protocol[DeviceDataT, ItemT, PointT, MetaT],
):
    """Device provider of exact region and classification operations."""


class RegionClassificationPrimitive(
    RegionPrimitive[HostDataT, DeviceDataT, ItemT, PointT],
    ClassificationPrimitive[HostDataT, DeviceDataT, ItemT, PointT, MetaT],
    Protocol[HostDataT, DeviceDataT, ItemT, PointT, MetaT],
):
    """Provider of both closed-region and classification operations."""


@dataclass(frozen=True)
class RegionClassifyQuery(ArrayQuery, Generic[HostDataT, DeviceDataT, PointT, HostMetaT, MetaT]):
    metadata_host_type: type | None

    def __call__(self, boundary, lower, upper, *, order=None):
        if self.metadata_host_type is not None and not isinstance(boundary.core, self.metadata_host_type):
            raise TypeError(f"boundary core must be an instance of {self.metadata_host_type.__name__}")
        tree, geometry = boundary.data
        lower, shape = flatten_vector_queries(lower, self.primitive.space.dimension)
        upper, other = flatten_vector_queries(upper, self.primitive.space.dimension)
        if shape != other:
            raise ValueError("box lower and upper batch shapes must match")
        return self.launch(tree, geometry, shape, lower, upper, order=order,
                           metadata=(boundary.core,))


def bind(spec, region_policy: RegionIntersectionPolicy | None = None, classify_policy=None,
         *, arithmetic: Arithmetic = FP32, metadata_host_type=None, stack_capacity=STACK_CAPACITY, block_dim=128):
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    region_policy = resolve_capability(primitive, REGION, region_policy, arithmetic=arithmetic)
    classify_policy = resolve_capability(primitive, CLASSIFICATION, classify_policy, arithmetic=arithmetic)
    return _make_region_classify(primitive, arithmetic, region_policy, classify_policy,
                                 metadata_host_type=metadata_host_type, stack_capacity=stack_capacity, block_dim=block_dim)


@cache_query
def _make_region_classify(primitive, arithmetic, region_policy, classify_policy, *,
                          metadata_host_type, stack_capacity, block_dim):
    spec = IndexSpec(primitive)
    # The grouped packed region walk reduced large-batch classification time
    # on both 1.3M meshes before point classification handles the remaining boxes.
    exact = bind_region(spec, region_policy, arithmetic=arithmetic, mode="any", stack_capacity=stack_capacity,
                        block_dim=block_dim)
    point = bind_classification(spec, classify_policy, arithmetic=arithmetic, stack_capacity=stack_capacity,
                          block_dim=block_dim)
    Vec, Geometry, Meta = primitive.space.point_type, primitive.data_type, classify_policy.metadata_type

    @wp.func
    def classify_region(lower: Vec, upper: Vec, tree: DeviceTree, geometry: Geometry, meta: Meta):
        if not wp.static(classify_policy.valid)(meta):
            return 0, -1
        count, status = wp.static(exact.device)(lower, upper, tree, geometry)
        if status < 0:
            return 0, -1
        if count != 0:
            return 0, 1
        sign, point_status = wp.static(point.device)(lower, tree, geometry, meta)
        if point_status < 0:
            return 0, -1
        if sign == 0.0:
            return 0, 1
        return wp.where(sign < 0.0, 1, -1), 1

    inputs = [("lower", wp.array(dtype=Vec)), ("upper", wp.array(dtype=Vec))]
    outputs = [("out_class", wp.array(dtype=wp.int32)), ("out_status", wp.array(dtype=wp.int32))]
    body = ["result, status = wp.static(classify_region)(read_lower(lower, i), read_upper(upper, i), tree, geometry, meta)",
            "store_array(out_class, i, result)", "store_array(out_status, i, status)"]
    return bind_query(RegionClassifyQuery, "region_classify_kernel", primitive, inputs,
                      outputs, body, {"classify_region": classify_region}, block_dim, abi=TRAVERSAL_ABI, arithmetic=arithmetic, device=classify_region, groups=(("meta", Meta),),
                      metadata_host_type=metadata_host_type,
                      native_providers=(region_policy, classify_policy),
                      components=(("intersection", "exact_policy"), ("classification", "policy"),
                                  ("region_scheduling", dict(exact.components)["scheduling"])))
