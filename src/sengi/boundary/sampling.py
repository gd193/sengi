"""Boundary sampling metadata and measure preparation."""
from dataclasses import dataclass
from typing import Any, Callable, Generic, Protocol, TypeVar, runtime_checkable

import jax
from jax.typing import ArrayLike
import jax.numpy as jnp
import numpy as np
import warp as wp

from sengi.util.headers import NativeHeaders, resolve_native_headers
from sengi.bvh.index import IndexData
from sengi.boundary.metadata import _reduce_nodes
from sengi.warp.contracts import Capability, DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, as_warp_function, resolve_capability, warp_struct

I = TypeVar("I")
P = TypeVar("P")
D = TypeVar("D")
H = TypeVar("H")
CH = TypeVar("CH")


@warp_struct
class SamplingMeta:
    primitive_weight: wp.array(dtype=wp.float32)
    node_weight: wp.array(dtype=wp.float32)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SamplingData(Generic[H]):
    data: IndexData[H]
    primitive_weight: ArrayLike
    node_weight: ArrayLike


@dataclass(frozen=True)
class MeasureOps(Generic[I, P, CH]):
    """sample(item, uniforms2) returns point, normal and conditional density."""
    sample: WarpFunction[[I, wp.vec2], tuple[P, P, float]]
    weights: Callable[[CH], ArrayLike]
    native: NativeHeaders | None = None

    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.sample)


@runtime_checkable
class _HasSampling(Protocol):
    @property
    def measure(self) -> MeasureOps[Any, Any, Any]: ...


MEASURE = Capability(_HasSampling, lambda provider: provider.measure, MeasureOps)


@runtime_checkable
class SamplingDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P, CH]):
    @property
    def measure(self) -> MeasureOps[I, P, CH]: ...


class SamplingPrimitive(PrimitiveSpec[H, D, I, P], SamplingDevicePrimitive[D, I, P, CH],
                       Protocol[H, D, I, P, CH]):
    """Host-packable provider of measure operations."""


def prepare_boundary_sample(spec, boundary, measure=None):
    """Use the same measure record when preparing weights and querying."""
    tree = boundary.data.tree
    tree.validate_geometry(boundary.data.geometry, spec.primitive)
    measure = resolve_capability(spec.primitive, MEASURE, measure)
    raw = measure.weights(boundary.core)
    if np.iscomplexobj(raw):
        raise ValueError("sampling weights must be real")
    checked = np.asarray(raw, np.float64)
    if (checked.shape != tree.prim_ids.shape or not np.isfinite(checked).all() or np.any(checked < 0)
            or np.any(checked > np.finfo(np.float32).max)):
        raise ValueError("sampling weights must have one finite float32 value per leaf primitive")
    values = checked.astype(np.float32)
    primitive_weight = jnp.asarray(raw, dtype=jnp.float32, device=tree.node_lower.sharding)
    nodes = _reduce_nodes(tree, values, lambda a: a.sum(axis=0, dtype=np.float32))
    if not np.isfinite(nodes).all():
        raise ValueError("subtree sampling weight exceeds float32 range")
    return SamplingData(boundary.data, primitive_weight,
                        jnp.asarray(nodes, device=tree.node_lower.sharding))


@wp.func
def sample_triangle_coordinates(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                                u: wp.float64, v: wp.float64) -> wp.vec3d:
    """Map a uniform square to uniform area on a triangle."""
    root = wp.sqrt(u)
    one = wp.float64(1.0)
    return (one - root) * a + root * ((one - v) * b + v * c)
