"""Concrete structural and descriptor extensions agree on the four type axes."""
from sengi import bvh
from typing import assert_type
import warp as wp
from sengi.geometry.space import Space3
from sengi.metrics.nearest import Euclidean, MetricOps, projected_euclidean
from sengi.primitives.spec import Primitive
from sengi.warp.contracts import PrimitiveSpec, warp_func
from sengi.warp.native import NativeHeaderProvider, NativeHeaders, resolve_native_headers
from sengi.queries.nearest import bind as bind_nearest
from tests.typing.warp_api.valid import Device, Host, Item, callbacks

from tests.typing.warp_api.real_extension import (
    ExternalPoints, external_load as load, external_bounds as bounds_of_item,
)

@warp_func
def closest(query: wp.vec3, item: Item) -> wp.vec3:
    return item.position

external = ExternalPoints()
structural: PrimitiveSpec[Host, Device, Item, wp.vec3] = external
native_provider: NativeHeaderProvider = structural.space
assert_type(resolve_native_headers(native_provider), NativeHeaders | None)
metric_provider: NativeHeaderProvider = Euclidean()
assert_type(resolve_native_headers(metric_provider), NativeHeaders | None)
bounds = external.bounds
pack = external.pack
descriptor: Primitive[Host, Device, Item, wp.vec3] = Primitive(
    space=Space3(), data_type=Device, load=load,
    bounds_of_item=bounds_of_item, host_bounds=bounds, host_pack=pack,
    item_type=Item, euclidean=projected_euclidean(Space3(), Device, load, closest),
)
assert_type(callbacks.bind(structural), MetricOps[wp.vec3, Device, Item, wp.vec3, wp.vec3])
assert_type(Euclidean().bind(descriptor), MetricOps[wp.vec3, Device, Item, wp.vec3, wp.vec3])
bind_nearest(bvh.IndexSpec(structural), callbacks)
bind_nearest(bvh.IndexSpec(descriptor), Euclidean())
