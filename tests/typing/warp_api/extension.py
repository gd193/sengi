"""Concrete structural and explicit metric bindings retain their type axes."""
from sengi.util.precision import FP32
from sengi import bvh
from typing import Literal, assert_type

import warp as wp

from sengi.geometry.space import Space3
from sengi.metrics.nearest import Euclidean, MetricOps, projected_euclidean
from sengi.warp.contracts import PrimitiveSpec, warp_func
from sengi.util.headers import NativeHeaderProvider, NativeHeaders, resolve_native_headers
from sengi.queries.nearest import bind as bind_nearest
from tests.typing.warp_api.valid import Device, Host, Item, callbacks
from tests.typing.warp_api.real_extension import ExternalPoints, external_load


@warp_func
def closest(query: wp.vec3, item: Item) -> wp.vec3:
    return item.position


external = ExternalPoints()
structural: PrimitiveSpec[Host, Device, Item, wp.vec3] = external
native_provider: NativeHeaderProvider = structural.space
assert_type(structural.space.sah_measure, Literal["surface_area"])
assert_type(resolve_native_headers(native_provider), NativeHeaders | None)
metric_provider: NativeHeaderProvider = Euclidean()
assert_type(resolve_native_headers(metric_provider), NativeHeaders | None)
ops = projected_euclidean(Space3(), Device, external_load, closest)
metric = Euclidean.with_ops(ops)
assert_type(callbacks.bind(structural, FP32), MetricOps[wp.vec3, Device, Item, wp.vec3, wp.vec3])
assert_type(metric.bind(structural, FP32), MetricOps[wp.vec3, Device, Item, wp.vec3, wp.vec3])
bind_nearest(bvh.IndexSpec(structural), callbacks)
bind_nearest(bvh.IndexSpec(structural), metric)
