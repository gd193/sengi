"""Host contracts for the four statically specialized ray modes."""
from sengi.bvh.device_tree import DeviceTree
from typing import Any, Generic, Literal, TypeVar, overload
import jax
from jax.typing import ArrayLike
from sengi.queries.domain import RayOps
from sengi.warp.launch import ArrayQuery
from sengi.warp.contracts import DevicePrimitiveSpec, PrimitiveSpec, WarpFunction, DeviceArray, DeviceArray2D
from sengi.bvh.index import IndexData, IndexSpec

H = TypeVar("H")
D = TypeVar("D")
I = TypeVar("I")
P = TypeVar("P")
S = TypeVar("S")
Mode = TypeVar("Mode", Literal["first"], Literal["any"], Literal["count"], Literal["all"])
RayMode = Literal["first", "any", "count", "all"]

class _RayDevice:
    @overload
    def __get__(self, obj: RayQuery[H, D, I, P, Literal["first"]], objtype: type[object] | None = ...) -> WarpFunction[[P, P, float, float, int, DeviceTree, D, DeviceArray[float], DeviceArray[int], DeviceArray[int], DeviceArray[int], int], None]: ...
    @overload
    def __get__(self, obj: RayQuery[H, D, I, P, Literal["all"]], objtype: type[object] | None = ...) -> WarpFunction[[P, P, float, float, int, DeviceTree, D, DeviceArray2D[float], DeviceArray2D[int], DeviceArray[int], DeviceArray[int], int], None]: ...
    @overload
    def __get__(self, obj: RayQuery[H, D, I, P, Literal["any"]] | RayQuery[H, D, I, P, Literal["count"]], objtype: type[object] | None = ...) -> WarpFunction[[P, P, float, float, int, DeviceTree, D, DeviceArray[int], DeviceArray[int], int], None]: ...

class RayQuery(ArrayQuery, Generic[H, D, I, P, Mode]):
    mode: Mode
    exclusion: bool
    device: _RayDevice
    @overload
    def __call__(self: RayQuery[H, D, I, P, Literal["first"]], data: IndexData[H], origin: ArrayLike, direction: ArrayLike, max_t: ArrayLike = ..., *, min_t: ArrayLike = ..., exclude_face: ArrayLike | None = ..., max_hits: None = ...) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]: ...
    @overload
    def __call__(self: RayQuery[H, D, I, P, Literal["any"]], data: IndexData[H], origin: ArrayLike, direction: ArrayLike, max_t: ArrayLike = ..., *, min_t: ArrayLike = ..., exclude_face: ArrayLike | None = ..., max_hits: None = ...) -> tuple[jax.Array, jax.Array]: ...
    @overload
    def __call__(self: RayQuery[H, D, I, P, Literal["count"]], data: IndexData[H], origin: ArrayLike, direction: ArrayLike, max_t: ArrayLike = ..., *, min_t: ArrayLike = ..., exclude_face: ArrayLike | None = ..., max_hits: None = ...) -> tuple[jax.Array, jax.Array]: ...
    @overload
    def __call__(self: RayQuery[H, D, I, P, Literal["all"]], data: IndexData[H], origin: ArrayLike, direction: ArrayLike, max_t: ArrayLike = ..., *, min_t: ArrayLike = ..., exclude_face: ArrayLike | None = ..., max_hits: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]: ...

@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, I, P]], mode: Mode = "first", *, ops: RayOps[D, S], exclude: bool = ..., stack_capacity: int = ..., block_dim: int = ..., group_leaves: bool | None = ...) -> RayQuery[H, D, I, P, Mode]: ...
@overload
def bind(spec: IndexSpec[PrimitiveSpec[H, D, I, P]], mode: Mode = "first", *, ops: None = ..., exclude: bool = ..., stack_capacity: int = ..., block_dim: int = ..., group_leaves: bool | None = ...) -> RayQuery[H, D, I, P, Mode]: ...
@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, I, P]], mode: Mode = "first", *, ops: RayOps[D, S], exclude: bool = ..., stack_capacity: int = ..., block_dim: int = ..., group_leaves: bool | None = ...) -> RayQuery[Any, D, I, P, Mode]: ...
@overload
def bind(spec: IndexSpec[DevicePrimitiveSpec[D, I, P]], mode: Mode = "first", *, ops: None = ..., exclude: bool = ..., stack_capacity: int = ..., block_dim: int = ..., group_leaves: bool | None = ...) -> RayQuery[Any, D, I, P, Mode]: ...
