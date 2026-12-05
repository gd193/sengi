"""Static boundary classification operations."""
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

from sengi.warp.contracts import CapabilityFamily, Capability, DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, WarpType, as_warp_function
from sengi.util.headers import NativeHeaders, resolve_native_headers


H = TypeVar("H")
I = TypeVar("I")
P = TypeVar("P")
D = TypeVar("D")
CD = TypeVar("CD")


@dataclass(frozen=True)
class ClassificationOps(Generic[P, D, CD]):
    """event(point, data, slot, id, meta): 0 miss, 1 parity, 2 contact, -1 failure."""
    metadata_type: WarpType[CD]
    valid: WarpFunction[[CD], bool]
    event: WarpFunction[[P, D, int, int, CD], int]

    native: NativeHeaders | None = None


    def __post_init__(self):
        resolve_native_headers(self)
        as_warp_function(self.valid)
        as_warp_function(self.event)


@runtime_checkable
class _HasClassification(Protocol):
    @property
    def classification(self) -> CapabilityFamily[ClassificationOps[Any, Any, Any]]: ...


CLASSIFICATION = Capability(_HasClassification, lambda provider: provider.classification, ClassificationOps, specialized=True)


@runtime_checkable
class ClassificationDevicePrimitive(DevicePrimitiveSpec[D, I, P], Protocol[D, I, P, CD]):
    @property
    def classification(self) -> CapabilityFamily[ClassificationOps[P, D, CD]]: ...


class ClassificationPrimitive(PrimitiveSpec[H, D, I, P], ClassificationDevicePrimitive[D, I, P, CD],
                       Protocol[H, D, I, P, CD]):
    """Host-packable provider of classification operations."""
