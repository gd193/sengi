"""Typed boundary sampling metadata and measure preparation."""
from dataclasses import dataclass
from typing import Any, Callable, Generic, Protocol, TypeVar, overload, runtime_checkable

import warp as wp
from jax.typing import ArrayLike

from sengi.util.precision import Arithmetic, FP32
from sengi.util.headers import NativeHeaders
from sengi.boundary.data import BoundaryData
from sengi.bvh.index import IndexData, IndexSpec
from sengi.warp.contracts import CapabilityFamily, Capability, DeviceArray, DevicePrimitiveSpec, PrimitiveSpec, WarpFunction

I = TypeVar("I")
P = TypeVar("P")
H = TypeVar("H")
CH = TypeVar("CH")
D = TypeVar("D")
FH = TypeVar("FH")


class SamplingMeta:
    primitive_weight: DeviceArray[float]
    node_weight: DeviceArray[float]


@dataclass(frozen=True, eq=False)
class SamplingData(Generic[H]):
    data: IndexData[H]
    primitive_weight: ArrayLike
    node_weight: ArrayLike


@dataclass(frozen=True)
class MeasureOps(Generic[I, P, CH]):
    sample: WarpFunction[[I, wp.vec2], tuple[P, P, float]]
    weights: Callable[[CH], ArrayLike]
    native: NativeHeaders | None = None


@runtime_checkable
class _HasSampling(Protocol):
    @property
    def measure(self) -> CapabilityFamily[MeasureOps[Any, Any, Any]]: ...


MEASURE = Capability(_HasSampling, lambda provider: provider.measure, MeasureOps)


@runtime_checkable
class SamplingDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P, CH]):
    @property
    def measure(self) -> CapabilityFamily[MeasureOps[I, P, CH]]: ...


class SamplingPrimitive(PrimitiveSpec[H, D, I, P], SamplingDevicePrimitive[D, I, P, CH],
                       Protocol[H, D, I, P, CH]):
    """Host-packable provider of measure operations."""



@overload
def prepare_boundary_sample(spec: IndexSpec[SamplingPrimitive[H, D, I, P, CH]],
                            boundary: BoundaryData[H, CH, FH], measure: None = ..., *, arithmetic: Arithmetic = FP32) -> SamplingData[H]: ...
@overload
def prepare_boundary_sample(spec: IndexSpec[PrimitiveSpec[H, D, I, P]],
                            boundary: BoundaryData[H, CH, FH], measure: MeasureOps[I, P, CH], *, arithmetic: Arithmetic = FP32) -> SamplingData[H]: ...
