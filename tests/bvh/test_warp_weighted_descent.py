"""Packed weighted selection from caller-owned Warp kernels."""
import numpy as np
import pytest
import warp as wp

from sengi import bvh
from sengi.bvh.device_tree import DeviceTree, pack_device_tree
from sengi.bvh.traversal.weighted import make_weighted_descent
from sengi.primitives.points import Points2
from sengi.util.headers import NativeHeaders
from tests.support._warp_device import device_payload, run_kernel


@wp.struct
class Interval:
    minimum: float
    maximum: float


def _interval(minimum, maximum):
    result = Interval()
    result.minimum = minimum
    result.maximum = maximum
    return result


@wp.func
def _intersects(query: Interval, lower: wp.vec3, upper: wp.vec3):
    return lower[0] <= query.maximum and upper[0] >= query.minimum


def _launch(tree, weights, context_type, contexts, uniforms, predicate, *, native=None):
    descent = make_weighted_descent(context_type, predicate, native=native)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(tree: DeviceTree, weights: wp.array(dtype=float),
               contexts: wp.array(dtype=context_type), uniforms: wp.array(dtype=float),
               result: wp.array(dtype=wp.vec4)):
        tid = wp.tid()
        begin, end, u, p = wp.static(descent.device)(tree, contexts[tid], weights, uniforms[tid])
        result[tid] = wp.vec4(float(begin), float(end), u, p)

    device = wp.get_device("cuda:0") if wp.is_cuda_available() else wp.get_device("cpu")
    inputs = [device_payload(DeviceTree, tree, device),
              wp.array(weights, dtype=float, device=device),
              wp.array(contexts, dtype=context_type, device=device),
              wp.array(uniforms, dtype=float, device=device)]
    return run_kernel(kernel, len(uniforms), inputs, [(len(uniforms), wp.vec4)],
                      queries=(descent,), device=device)[0]


def _tree():
    # The left subtree has depth two. The right child is a grouped leaf.
    # Slot order is deliberately different from both node and original ID order.
    lo = np.array([[0, 0, 0], [0, 0, 0], [3, 0, 0], [0, 0, 0], [1, 0, 0]], np.float32)
    hi = np.array([[4, 0, 0], [1, 0, 0], [4, 0, 0], [0, 0, 0], [1, 0, 0]], np.float32)
    primitive = Points2()
    return pack_device_tree(
        bvh.IndexSpec(primitive), primitive.data([[4., 0.], [1., 0.], [3., 0.], [0., 0.]]),
        lo, hi, np.array([1, 3, -1, -1, -1], np.int32),
        np.array([2, 4, -1, -1, -1], np.int32), np.array([0, 0, 0, 2, 3], np.int32),
        np.array([0, 0, 2, 1, 1], np.int32), np.array([2, 0, 3, 1], np.int32),
    )[0]


def test_weighted_split_endpoints_and_remapping():
    f32 = np.float32
    split, half = f32(.125), f32(.5)

    def below(value):
        return np.nextafter(value, f32(0))

    def above(value):
        return np.nextafter(value, f32(1))

    u = np.array([0, below(split), split, above(split), .25,
                  below(half), half, above(half), below(f32(1))], np.float32)
    left = u[:6] / half
    expected = [
        *((2, 3, value / f32(.25), .125) for value in left[:2]),
        *((3, 4, (value - f32(.25)) / f32(.75), .375) for value in left[2:]),
        *((0, 2, (value - half) / half, .5) for value in u[6:]),
    ]
    expected = np.asarray(expected, np.float32)
    expected[:, 2] = np.clip(expected[:, 2], 0, below(f32(1)))
    actual = _launch(_tree(), [8, 4, 4, 1, 3], Interval,
                     [_interval(-1., 5.)] * len(u), u, _intersects)
    np.testing.assert_array_equal(actual, expected)


def test_weighted_remap_is_clamped_below_one():
    f32 = np.float32
    u = np.nextafter(f32(1), f32(0))
    threshold = f32(1) / f32(3)
    # The float32 right-branch remap rounds to exactly one here.
    assert (u - threshold) / (f32(1) - threshold) == f32(1)
    actual = _launch(_tree(), [3, 1, 2, .5, .5], Interval, [_interval(-1., 5.)], [u], _intersects)
    np.testing.assert_array_equal(actual, [[0, 2, u, f32(1) - threshold]])


def test_weighted_rejected_paths_and_zero_child_weights():
    tree = _tree()
    actual = _launch(tree, [8, 4, 4, 1, 3], Interval,
                     [_interval(0., 0.), _interval(3., 4.), _interval(5., 6.),
                      _interval(2., 2.), _interval(.5, .5)],
                     [.75] * 5, _intersects)
    np.testing.assert_array_equal(actual, [[2, 3, .75, 1], [0, 2, .75, 1], *([[0, 0, 0, 0]] * 3)])
    contexts = [_interval(-1., 5.)]
    for weights, expected in (([4, 0, 4, 0, 0], [0, 2, .25, 1]),
                              ([4, 4, 0, 0, 4], [3, 4, .25, 1]),
                              ([0, 0, 0, 0, 0], [0, 0, 0, 0])):
        np.testing.assert_array_equal(
            _launch(tree, weights, Interval, contexts, [.25], _intersects), [expected])


@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_weighted_leaf_empty_and_native_predicate(tmp_path, builder):
    header = tmp_path / "weighted_cutoff.h"
    header.write_text("CUDA_CALLABLE inline bool at_most(float x, float cap) { return x <= cap; }\n")
    native = NativeHeaders((tmp_path,), (header.name,))

    @wp.func_native("return at_most(lower[0], cutoff[0]);")
    def below(cutoff: wp.vec2, lower: wp.vec3, upper: wp.vec3) -> bool: ...

    primitive = Points2()
    for points, weights, expected in [
        ([[1., 0.], [2., 0.]], [3.], [[0, 2, .5, 1], [0, 0, 0, 0]]),
        (np.empty((0, 2), np.float32), [], [[0, 0, 0, 0]] * 2),
    ]:
        tree = bvh.build(primitive, primitive.data(points), config=bvh.Config(leaf_size_threshold=4),
                         builder=builder).data.tree
        actual = _launch(tree, weights, wp.vec2, [[1., 7.], [0., 7.]], [.5, .5], below, native=native)
        np.testing.assert_array_equal(actual, expected)


def test_weighted_requires_warp_predicate():
    with pytest.raises(TypeError, match="Warp"):
        make_weighted_descent(Interval, lambda query, lower, upper: True)


def test_weighted_descent_is_shared_across_equivalent_calls():
    first = make_weighted_descent(Interval, _intersects)
    assert make_weighted_descent(Interval, _intersects, native=None) is first
    assert "build_options" not in repr(first)
