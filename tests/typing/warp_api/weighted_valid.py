"""Type inference for weighted descent with a caller-owned context."""
from typing import assert_type, cast

import warp as wp

from sengi.bvh.device_tree import DeviceTree
from sengi.bvh.traversal.weighted import WeightedDescent, make_weighted_descent
from sengi.warp.contracts import DeviceArray, warp_func, warp_struct


@warp_struct
class Interval:
    left: float
    right: float


@warp_func
def overlaps(query: Interval, lower: wp.vec3, upper: wp.vec3) -> bool:
    return cast(float, lower[0]) <= query.right and cast(float, upper[0]) >= query.left


def check(tree: DeviceTree, query: Interval, weights: DeviceArray[float]) -> None:
    descent = make_weighted_descent(Interval, overlaps)
    assert_type(descent, WeightedDescent[Interval])
    assert_type(descent.device(tree, query, weights, 0.5), tuple[int, int, float, float])
