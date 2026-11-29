"""Typed contracts for native ray crossing operations."""
from dataclasses import dataclass
from typing import Generic, TypeVar, overload
import warp as wp
from sengi.warp.native import NativeHeaders
from sengi.warp import contracts
from sengi.warp.contracts import WarpFunction, WarpType

D = TypeVar("D")
S = TypeVar("S")

@dataclass(frozen=True)
class RayOps(Generic[D, S]):
    intersect: WarpFunction[[contracts.Ray, float, float, D, int, bool, bool], wp.vec2] | None
    state_type: WarpType[S]
    next_hit: WarpFunction[[contracts.Ray, float, float, D, int, S, bool, bool], tuple[S, float, int]] | None
    native: NativeHeaders | None = None
    # An explicit RayOps[D, S] can supply D when no callback is supplied.
    @overload
    def __init__(self, intersect: WarpFunction[[contracts.Ray, float, float, D, int, bool, bool], wp.vec2] | None = ..., *, state_type: WarpType[S], next_hit: WarpFunction[[contracts.Ray, float, float, D, int, S, bool, bool], tuple[S, float, int]] | None = ..., native: NativeHeaders | None = ...) -> None: ...  # pyright: ignore[reportInvalidTypeVarUse]
    @overload
    def __init__(self, intersect: WarpFunction[[contracts.Ray, float, float, D, int, bool, bool], wp.vec2] | None, state_type: WarpType[S], next_hit: WarpFunction[[contracts.Ray, float, float, D, int, S, bool, bool], tuple[S, float, int]] | None = ..., *, native: NativeHeaders | None = ...) -> None: ...
    @overload
    def __init__(self, intersect: WarpFunction[[contracts.Ray, float, float, D, int, bool, bool], wp.vec2] | None = ..., *, next_hit: None = ..., native: NativeHeaders | None = ...) -> None: ...  # pyright: ignore[reportInvalidTypeVarUse]
