"""Statically bound weighted descent over packed BVH nodes."""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Generic, TypeVar

import warp as wp

from sengi.bvh.device_tree import DeviceTree
from sengi.bvh.traversal.abi import TRAVERSAL_ABI
from sengi.bvh.traversal.nodes import node_functions
from sengi.warp.contracts import DeviceArray, WarpFunction, WarpType, as_warp_function
from sengi.util.headers import NativeHeaders, merge_native_headers, merge_native_options

Q = TypeVar("Q")


@dataclass(frozen=True)
class WeightedDescent(Generic[Q]):
    """A device descent and its native requirements for caller-owned kernels."""

    device: WarpFunction[[DeviceTree, Q, DeviceArray[float], float], tuple[int, int, float, float]]
    build_options: wp.ModuleBuildOptions = field(repr=False)


def make_weighted_descent(
    query_type: WarpType[Q],
    node_overlaps: WarpFunction[[Q, wp.vec3, wp.vec3], bool],
    *,
    native: NativeHeaders | None = None,
) -> WeightedDescent[Q]:
    """Bind node eligibility and return a device call selecting one leaf.

    Pass a validated uniform in [0, 1) and one finite nonnegative float32
    weight per packed node. Each pair of raw child weights must have a finite
    float32 sum. The result is (begin, end, remapped uniform, path probability).
    An empty tree or a rejected path returns (0, 0, 0.0, 0.0).
    """
    # Normalize the inputs so equivalent calls share one specialization.
    return _weighted_descent(query_type, as_warp_function(node_overlaps), merge_native_headers(native))


@lru_cache(maxsize=None)
def _weighted_descent(query_type, overlaps, headers):
    # Packed access decodes carried metadata without using the node index.
    nodes = node_functions(True)
    build = TRAVERSAL_ABI.build_options
    if headers is not None:
        build = merge_native_options(build, headers.to_build_options())

    @wp.func
    def descend(tree: DeviceTree, query: query_type, weights: wp.array(dtype=wp.float32),
                uniform: float):
        if tree.packed_nodes.shape[0] == 0 or weights[0] <= 0.0:
            return 0, 0, 0.0, 0.0
        lower, upper, current = wp.static(nodes.read)(tree, 0)
        if not wp.static(overlaps)(query, lower, upper):
            return 0, 0, 0.0, 0.0
        u, probability = float(uniform), float(1.0)
        while not wp.static(nodes.is_leaf)(tree, 0, current):
            left, right = wp.static(nodes.child_indices)(tree, 0, current)
            left_lower, left_upper, left_node = wp.static(nodes.read)(tree, left)
            a, b = float(0.0), float(0.0)
            if wp.static(overlaps)(query, left_lower, left_upper):
                a = weights[left]
            right_lower, right_upper, right_node = wp.static(nodes.read)(tree, right)
            if wp.static(overlaps)(query, right_lower, right_upper):
                b = weights[right]
            if a+b <= 0.0:
                return 0, 0, 0.0, 0.0
            threshold = a/(a+b)
            if b <= 0.0 or (a > 0.0 and u < threshold):
                probability *= threshold
                u /= threshold
                current = left_node
            else:
                probability *= 1.0-threshold
                u = (u-threshold)/(1.0-threshold)
                current = right_node
            u = wp.clamp(u, 0.0, 0.99999994)
        begin, end = wp.static(nodes.leaf_range)(tree, 0, current)
        return begin, end, u, probability

    return WeightedDescent(as_warp_function(descend), build)
