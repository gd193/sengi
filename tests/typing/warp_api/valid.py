"""A third-party extension uses only public contracts and concrete signatures."""
from sengi import bvh
from typing import Callable, assert_type
import warp as wp
from sengi.metrics.nearest import NearestCallbacks, MetricOps, Metric
from sengi.primitives.points.types import PointItem3, PointsData3
from sengi.primitives.points import Points3
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, TraversalHints, WarpFunction, as_warp_function, warp_func
from sengi.queries.nearest import bind as bind_nearest
from sengi.util.precision import CFP32, FP32
from sengi.util.headers import NativeHeaderProvider, NativeHeaders

from tests.typing.warp_api.real_extension import (
    ExternalArrays as Host, ExternalData as Device, ExternalItem as Item,
    builtin_evaluate, external_bound,
)
class OtherItem: ...

@warp_func
def evaluate(query: wp.vec3, item: Item) -> tuple[wp.vec3, float]:
    return query, 0.0

@warp_func
def lower_bound(query: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> float:
    return 0.0

callbacks: NearestCallbacks[Item, wp.vec3] = NearestCallbacks(evaluate, lower_bound)
typed_evaluate: WarpFunction[[wp.vec3, Item], tuple[wp.vec3, float]] = evaluate
precision_provider: NativeHeaderProvider = FP32
assert_type(precision_provider.native, NativeHeaders)

def extension(primitive: PrimitiveSpec[Host, Device, Item, wp.vec3]) -> None:
    assert_type(callbacks.bind(primitive, FP32), MetricOps[wp.vec3, Device, Item, wp.vec3, wp.vec3])
    assert_type(callbacks.bind(primitive, FP32).traversal_hints, TraversalHints)
    policy: Metric[DevicePrimitiveSpec[Device, Item, wp.vec3], wp.vec3, Device, Item, wp.vec3, wp.vec3] = callbacks
    bind_nearest(bvh.IndexSpec(primitive), policy)
    bind_nearest(bvh.IndexSpec(primitive), evaluate=evaluate, lower_bound=lower_bound)

# Existing Warp functions require an explicit, reviewable signature boundary.
def existing(function: Callable[[wp.vec3, Item], tuple[wp.vec3, float]]) -> WarpFunction[[wp.vec3, Item], tuple[wp.vec3, float]]:
    return as_warp_function(function)

builtin_callbacks: NearestCallbacks[PointItem3, wp.vec3] = NearestCallbacks(builtin_evaluate, external_bound)
assert_type(builtin_callbacks.bind(Points3(), FP32), MetricOps[wp.vec3, PointsData3, PointItem3, wp.vec3, wp.vec3])
bind_nearest(bvh.IndexSpec(Points3()), builtin_callbacks)
bind_nearest(bvh.IndexSpec(Points3()), evaluate=builtin_evaluate, lower_bound=external_bound)

bind_nearest(bvh.IndexSpec(Points3()), arithmetic=FP32)
bind_nearest(bvh.IndexSpec(Points3()), arithmetic=CFP32)
