"""Static ray crossing operations."""
from dataclasses import dataclass
from typing import Generic, TypeVar, cast

from sengi.warp.native import NativeHeaders
from sengi.warp import contracts
from sengi.warp.contracts import WarpFunction, WarpType

import warp as wp


DeviceDataT = TypeVar("DeviceDataT")
StateT = TypeVar("StateT")


@dataclass(frozen=True)
class RayOps(Generic[DeviceDataT, StateT]):
    """Single hit or next_hit -> (state, t, flag): 1 hit, 0 done, -1 failure."""
    intersect: WarpFunction[[contracts.Ray, float, float, DeviceDataT, int, bool, bool], wp.vec2] | None = None
    state_type: WarpType[StateT] = cast(WarpType[StateT], wp.int32)
    next_hit: WarpFunction[[contracts.Ray, float, float, DeviceDataT, int, StateT, bool, bool], tuple[StateT, float, int]] | None = None

    native: NativeHeaders | None = None
