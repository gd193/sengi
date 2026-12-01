"""Reject incompatible contexts, host-only callbacks and integer weights."""
from typing import cast

import warp as wp

from sengi.bvh.device_tree import DeviceTree
from sengi.bvh.traversal.weighted import make_weighted_descent
from sengi.warp.contracts import DeviceArray
from weighted_valid import Interval, overlaps


def plain(query: Interval, lower: wp.vec3, upper: wp.vec3) -> bool:
    return cast(float, lower[0]) <= query.right and cast(float, upper[0]) >= query.left


def invalid(tree: DeviceTree, weights: DeviceArray[int], real_weights: DeviceArray[float]) -> None:
    descent = make_weighted_descent(Interval, overlaps)
    descent.device(tree, wp.vec3(0.0), real_weights, 0.5)  # expect: reportArgumentType
    descent.device(tree, Interval(), weights, 0.5)  # expect: reportArgumentType
    make_weighted_descent(Interval, plain)  # expect: reportArgumentType
