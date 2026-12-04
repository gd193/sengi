from dataclasses import dataclass
from typing import Generic, TypeVar

import warp as wp

from sengi.bvh.device_tree import DeviceTree
from sengi.warp.contracts import DeviceArray, WarpFunction, WarpType
from sengi.util.headers import NativeHeaders

Q = TypeVar("Q")

@dataclass(frozen=True)
class WeightedDescent(Generic[Q]):
    device: WarpFunction[[DeviceTree, Q, DeviceArray[float], float], tuple[int, int, float, float]]
    build_options: wp.ModuleBuildOptions

def make_weighted_descent(
    query_type: WarpType[Q],
    node_overlaps: WarpFunction[[Q, wp.vec3, wp.vec3], bool],
    *,
    native: NativeHeaders | None = ...,
) -> WeightedDescent[Q]: ...
