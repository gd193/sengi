"""Each marked line must produce a real diagnostic; no ignore comments."""
from sengi.util.precision import FP32
from sengi import bvh
from sengi.bvh.device_tree import TreeData
from sengi.bvh.tree import validate_tree
import jax
import warp as wp
from sengi.metrics.nearest import Euclidean, NearestCallbacks, Metric
from sengi.jax.ffi import flatten_vector_queries
from sengi.primitives.points import Points3
from sengi.primitives.segments.types import SegmentsArrays3
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, TraversalHints, warp_func
from sengi.util.headers import NativeHeaderProvider, resolve_native_headers
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.radius import bind as bind_radius
from tests.typing.warp_api.valid import Device, Host, Item, OtherItem, evaluate, lower_bound
from tests.typing.warp_api.real_extension import ExternalPoints, external_evaluate, external_bound

@warp_func
def wrong_item(query: wp.vec3, item: OtherItem) -> tuple[wp.vec3, float]:
    return query, 0.0

@warp_func
def wrong_query(query: float, item: Item) -> tuple[wp.vec3, float]:
    return wp.vec3(query), 0.0

@warp_func
def wrong_return(query: wp.vec3, item: Item) -> tuple[wp.vec3, str]:
    return query, "not a score"

@warp_func
def wrong_bound(query: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> str:
    return "not a bound"

bad_item: NearestCallbacks[Item, wp.vec3] = NearestCallbacks[Item, wp.vec3](wrong_item, lower_bound)  # expect: reportArgumentType
bad_query: NearestCallbacks[Item, wp.vec3] = NearestCallbacks[Item, wp.vec3](wrong_query, lower_bound)  # expect: reportArgumentType
bad_return: NearestCallbacks[Item, wp.vec3] = NearestCallbacks[Item, wp.vec3](wrong_return, lower_bound)  # expect: reportArgumentType
bad_bound: NearestCallbacks[Item, wp.vec3] = NearestCallbacks[Item, wp.vec3](evaluate, wrong_bound)  # expect: reportArgumentType


class InvalidNative:
    native = "quad.h"


bad_native: NativeHeaderProvider = InvalidNative()  # expect: reportAssignmentType


class MisspelledNative:
    naitve: None = None


resolve_native_headers(MisspelledNative())  # expect: reportArgumentType


def mismatches(primitive: PrimitiveSpec[Host, Device, Item, wp.vec3],
               other: PrimitiveSpec[Host, Device, OtherItem, wp.vec3],
               policy: Metric[DevicePrimitiveSpec[Device, OtherItem, wp.vec3], wp.vec3, Device, OtherItem, wp.vec3, wp.vec3]) -> None:
    callbacks: NearestCallbacks[Item, wp.vec3] = NearestCallbacks(evaluate, lower_bound)
    callbacks.bind(other, FP32)  # expect: reportArgumentType
    bind_nearest(bvh.IndexSpec(primitive), policy)  # expect: reportArgumentType # expect: reportCallIssue
    bind_nearest(bvh.IndexSpec(primitive), evaluate=wrong_item, lower_bound=lower_bound)  # expect: reportArgumentType # expect: reportCallIssue
    bind_nearest(bvh.IndexSpec(primitive), evaluate=wrong_query, lower_bound=lower_bound)  # expect: reportArgumentType # expect: reportCallIssue
    bind_nearest(bvh.IndexSpec(primitive), evaluate=wrong_return, lower_bound=lower_bound)  # expect: reportArgumentType # expect: reportCallIssue

bind_nearest(bvh.IndexSpec(Points3()), evaluate=external_evaluate, lower_bound=external_bound)  # expect: reportArgumentType # expect: reportCallIssue
bind_nearest(bvh.IndexSpec(Points3()), NearestCallbacks(external_evaluate, external_bound))  # expect: reportArgumentType # expect: reportCallIssue

bind_nearest(bvh.IndexSpec(ExternalPoints()))  # expect: reportArgumentType # expect: reportCallIssue


def wrong_host_data(tree: TreeData, segments: SegmentsArrays3, queries: jax.Array) -> None:
    points_spec = bvh.IndexSpec(Points3())
    data = bvh.IndexData(tree, segments)
    bind_nearest(points_spec)(data, queries)  # expect: reportArgumentType
    bind_nearest(points_spec, Euclidean())(data, queries)  # expect: reportArgumentType
    bind_radius(points_spec)(data, queries, 1.0)  # expect: reportArgumentType
    bind_radius(points_spec, Euclidean())(data, queries, 1.0)  # expect: reportArgumentType

    spec = bvh.IndexSpec(ExternalPoints())
    callbacks = NearestCallbacks(external_evaluate, external_bound)
    bind_nearest(spec, callbacks)(data, queries)  # expect: reportArgumentType
    bind_radius(spec, callbacks)(data, queries, 1.0)  # expect: reportArgumentType

    validate_tree(tree, "2")  # expect: reportArgumentType
    flatten_vector_queries(queries, "3")  # expect: reportArgumentType

bad_hints = TraversalHints(grouped_leaves="yes")  # expect: reportArgumentType


def invalid_arithmetic(spec: bvh.IndexSpec[Points3]) -> None:
    bind_nearest(spec, arithmetic="cfp32")  # expect: reportCallIssue # expect: reportArgumentType
