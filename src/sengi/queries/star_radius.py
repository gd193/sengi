"""Star radius from the nearest visible boundary feature."""
from dataclasses import dataclass
from typing import Generic, TypeVar

import jax.numpy as jnp
import warp as wp

from sengi.util.precision import Arithmetic, FP32, normalize_arithmetic
from sengi.geometry.scalars import NAN_HEADERS, quiet_nan
from sengi.boundary.data import SILHOUETTE_FEATURES
from sengi.warp.contracts import resolve_capability
from sengi.bvh.device_tree import DeviceTree, STACK_CAPACITY
from sengi.bvh.index import IndexSpec
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.warp.launch import BoundQuery, cache_query
from sengi.util.headers import merge_native_options


H = TypeVar("H")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
P = TypeVar("P")
CH = TypeVar("CH")
FH = TypeVar("FH")
FD = TypeVar("FD")
FI = TypeVar("FI")


@dataclass(frozen=True)
class StarRadiusQuery(BoundQuery, Generic[H, D, ItemT, P, CH, FH, FD, FI]):
    silhouette: object

    def __call__(self, boundary, points, cap, *, order=None):
        _, distance, _, status = self.silhouette(boundary, points, cap, order=order)
        cap = jnp.asarray(cap, jnp.float32)
        valid = (status >= 0) & (cap >= 0.0) & ~jnp.isnan(cap)
        return (jnp.where(valid, jnp.minimum(cap, distance), jnp.nan),
                jnp.where(valid, 1, -1).astype(jnp.int32))


def bind(spec, *, arithmetic: Arithmetic = FP32, features=None, stack_capacity=STACK_CAPACITY, block_dim=64):
    arithmetic = normalize_arithmetic(arithmetic)
    primitive = spec.primitive
    features = resolve_capability(primitive, SILHOUETTE_FEATURES, features, arithmetic=arithmetic)
    return _make_star_radius(primitive, arithmetic, features, stack_capacity, block_dim)


@cache_query
def _make_star_radius(primitive, arithmetic, features, stack_capacity, block_dim):
    silhouette = bind_silhouette(IndexSpec(primitive), features=features, arithmetic=arithmetic,
                                 stack_capacity=stack_capacity, block_dim=block_dim)
    closest = silhouette.device
    Point = silhouette.query.ops.query_type
    Meta = silhouette.query.primitive.data_type

    @wp.func
    def device(point: Point, cap: float, tree: DeviceTree, meta: Meta):
        closest_point, distance, index, status = wp.static(closest)(point, cap, tree, meta)
        if status < 0 or not (cap >= 0.0):
            return quiet_nan(), -1
        return wp.min(cap, distance), 1

    return StarRadiusQuery(primitive, block_dim, silhouette,
                           device=device,
                           build_options=merge_native_options(silhouette.build_options, NAN_HEADERS.to_build_options()),
                           components=silhouette.components)
