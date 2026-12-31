"""Typed boundary sampling query."""
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, overload

import jax
import warp as wp
from jax.typing import ArrayLike
from sengi.jax.ffi import QueryOrder

from sengi.util.precision import Arithmetic, FP32
from sengi.util.headers import NativeHeaders
from sengi.boundary.sampling import MeasureOps, SamplingData, SamplingMeta, SamplingPrimitive, SamplingDevicePrimitive
from sengi.bvh.device_tree import DeviceTree
from sengi.bvh.index import IndexSpec
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, WarpType
from sengi.warp.launch import ArrayQuery

H = TypeVar("H")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
P = TypeVar("P")
Q = TypeVar("Q")
CH = TypeVar("CH")


@dataclass(frozen=True)
class RegionOps(Generic[Q, P]):
    query_type: WarpType[Q]
    query_shape: tuple[int, ...]
    valid: WarpFunction[[Q, float], bool]
    overlaps: WarpFunction[[Q, float, wp.vec3, wp.vec3], bool]
    contains: WarpFunction[[Q, float, P], bool]
    native: NativeHeaders | None = None


class BoundarySampleQuery(ArrayQuery, Generic[H, D, ItemT, P, Q]):
    device: WarpFunction[[Q, float, wp.vec3, DeviceTree, D, SamplingMeta], tuple[P, P, float, int, int]]
    region: RegionOps[Q, P]
    def __call__(self, metadata: SamplingData[H],
                 queries: ArrayLike, radii: ArrayLike, randoms: ArrayLike,
                 *, order: QueryOrder | None = ...) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    measure: MeasureOps[ItemT, P, CH], region: None = ...,
    *, arithmetic: Arithmetic = FP32, block_dim: int = ...) -> BoundarySampleQuery[H, D, ItemT, P, P]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, ItemT, P]],
    measure: MeasureOps[ItemT, P, CH], region: RegionOps[Q, P],
    *, arithmetic: Arithmetic = FP32, block_dim: int = ...) -> BoundarySampleQuery[H, D, ItemT, P, Q]: ...
@overload
def bind(spec: IndexSpec[SamplingPrimitive[H, D, ItemT, P, CH]],
    measure: None = ..., region: None = ...,
    *, arithmetic: Arithmetic = FP32, block_dim: int = ...) -> BoundarySampleQuery[H, D, ItemT, P, P]: ...
@overload
def bind(spec: IndexSpec[SamplingPrimitive[H, D, ItemT, P, CH]],
    measure: None = ..., *, arithmetic: Arithmetic = FP32, region: RegionOps[Q, P],
    block_dim: int = ...) -> BoundarySampleQuery[H, D, ItemT, P, Q]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]],
    measure: MeasureOps[ItemT, P, CH], region: None = ...,
    *, arithmetic: Arithmetic = FP32, block_dim: int = ...) -> BoundarySampleQuery[Any, D, ItemT, P, P]: ...

@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, ItemT, P]],
    measure: MeasureOps[ItemT, P, CH], region: RegionOps[Q, P],
    *, arithmetic: Arithmetic = FP32, block_dim: int = ...) -> BoundarySampleQuery[Any, D, ItemT, P, Q]: ...

@overload
def bind(spec: IndexSpec[SamplingDevicePrimitive[D, ItemT, P, CH]],
    measure: None = ..., region: None = ...,
    *, arithmetic: Arithmetic = FP32, block_dim: int = ...) -> BoundarySampleQuery[Any, D, ItemT, P, P]: ...

@overload
def bind(spec: IndexSpec[SamplingDevicePrimitive[D, ItemT, P, CH]],
    measure: None = ..., *, arithmetic: Arithmetic = FP32, region: RegionOps[Q, P],
    block_dim: int = ...) -> BoundarySampleQuery[Any, D, ItemT, P, Q]: ...

@overload
def bind(spec: IndexSpec[SamplingPrimitive[H, D, ItemT, P, CH]],
    measure: None, region: RegionOps[Q, P], *, arithmetic: Arithmetic = FP32,
    block_dim: int = ...) -> BoundarySampleQuery[H, D, ItemT, P, Q]: ...

@overload
def bind(spec: IndexSpec[SamplingDevicePrimitive[D, ItemT, P, CH]],
    measure: None, region: RegionOps[Q, P], *, arithmetic: Arithmetic = FP32,
    block_dim: int = ...) -> BoundarySampleQuery[Any, D, ItemT, P, Q]: ...
