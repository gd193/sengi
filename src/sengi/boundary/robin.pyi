"""Typed Robin boundary coefficients and metadata preparation."""
from dataclasses import dataclass
from typing import Generic, NamedTuple, TypeVar

import warp as wp
from jax.typing import ArrayLike

from sengi.boundary.data import BoundaryData
from sengi.bvh.device_tree import DeviceTree, TreeData
from sengi.bvh.index import IndexData
from sengi.warp.contracts import DeviceArray, WarpFunction, WarpType
from sengi.warp.native import NativeHeaders

H = TypeVar("H")
CH = TypeVar("CH")
FH = TypeVar("FH")
D = TypeVar("D")
ItemT = TypeVar("ItemT")
Q = TypeVar("Q")
CD = TypeVar("CD")
FD = TypeVar("FD")


class CoefficientMeta:
    primitive_bounds: DeviceArray[wp.vec2]
    node_bounds: DeviceArray[wp.vec2]


@dataclass(frozen=True)
class RobinOps(Generic[Q, D, ItemT, CD, FD]):
    query_type: WarpType[Q]
    query_shape: tuple[int, ...]
    valid: WarpFunction[[Q], bool]
    node_bound: WarpFunction[[Q, wp.vec3, wp.vec3, wp.vec2], float] | None
    primitive_bound: WarpFunction[[Q, ItemT, float], float] | None
    feature_bound: WarpFunction[[Q, wp.vec3, wp.vec3, wp.vec3, wp.vec3], float] | None
    node_bound_with_data: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int], float] | None = ...
    feature_bound_with_data: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int, int], float] | None = ...
    core_type: WarpType[CD] | None = ...
    feature_type: WarpType[FD] | None = ...
    to_score: WarpFunction[[float], float] | None = ...
    to_distance: WarpFunction[[float], float] | None = ...
    leaf_bound_with_data: WarpFunction[[Q, D, CD, CoefficientMeta, int, int, float], float] | None = ...
    node_visit: WarpFunction[[Q, DeviceTree, D, CD, FD, CoefficientMeta, int, wp.vec3, wp.vec3, float], tuple[float, float, bool, bool]] | None = ...
    native: NativeHeaders | None = None


class CoefficientData(NamedTuple):
    primitive_bounds: ArrayLike
    node_bounds: ArrayLike
class RobinData(NamedTuple, Generic[H, CH, FH]):
    data: IndexData[H]
    core: CH
    silhouette: FH
    coefficients: CoefficientData


def prepare_robin_coefficients(tree: TreeData, minimum: ArrayLike, maximum: ArrayLike | None = ...) -> CoefficientData: ...
def prepare_robin(boundary: BoundaryData[H, CH, FH], minimum: ArrayLike,
                  maximum: ArrayLike | None = ...) -> RobinData[H, CH, FH]: ...
