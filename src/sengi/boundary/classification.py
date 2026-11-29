"""Static boundary classification operations."""
from dataclasses import dataclass
from typing import Generic, TypeVar

from sengi.warp.contracts import WarpFunction, WarpType
from sengi.warp.native import NativeHeaders


PointT = TypeVar("PointT")
DeviceDataT = TypeVar("DeviceDataT")
MetaT = TypeVar("MetaT")


@dataclass(frozen=True)
class ClassificationOps(Generic[PointT, DeviceDataT, MetaT]):
    """event(point, data, slot, id, meta): 0 miss, 1 parity, 2 contact, -1 failure."""
    metadata_type: WarpType[MetaT]
    valid: WarpFunction[[MetaT], bool]
    event: WarpFunction[[PointT, DeviceDataT, int, int, MetaT], int]

    native: NativeHeaders | None = None
