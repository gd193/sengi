"""Reject unsafe tree payloads before GPU execution."""
from __future__ import annotations

import numpy as np
import pytest

from sengi.bvh.index import IndexSpec
from sengi.bvh.tree import BVHPayload, validate_tree


def _tree():
    return BVHPayload(
        root=np.array(0, dtype=np.int32), prim_ids=np.array([0, 1], dtype=np.int32),
        node_lower=np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=np.float32),
        node_upper=np.array([[2, 1, 0], [1, 1, 0], [2, 1, 0]], dtype=np.float32),
        node_left=np.array([1, -1, -1], dtype=np.int64),
        node_right=np.array([2, -1, -1], dtype=np.int32),
        node_leaf_offset=np.array([0, 0, 1], dtype=np.int32),
        node_leaf_count=np.array([0, 1, 1], dtype=np.int32),
    )


def test_payload_rejects_cycle_before_postorder_walk():
    tree = _tree()
    tree.node_right[0] = 0
    with pytest.raises(ValueError, match="cycle or shared child"):
        validate_tree(tree, len(tree.prim_ids))


@pytest.mark.parametrize("field,position,value,error", [
    ("root", (), 1, "root must be node 0"),
    ("prim_ids", 1, 0, "permutation"),
    ("node_left", 0, 1 << 31, "exceeds int32 indexing"),
    ("node_leaf_offset", 2, 0, "overlap"),
    ("node_lower", (1, 1), .5, "leaf bounds must enclose"),
    ("node_upper", (0, 1), .5, "internal bounds must enclose"),
])
def test_packing_rejects_invalid_binary_layout(field, position, value, error):
    pytest.importorskip("warp")
    from sengi.bvh.device_tree import pack_built_tree
    from sengi.primitives.points import Points2

    tree = _tree()
    getattr(tree, field)[position] = value
    primitive = Points2()
    data = primitive.data([[0., 0.], [2., 0.]])
    lo, hi = (primitive.space.embed_points_np(b) for b in primitive.bounds(data))
    with pytest.raises(ValueError, match=error):
        pack_built_tree(IndexSpec(primitive), data, tree, lo, hi)


@pytest.mark.parametrize("dtype,x,error", [
    (np.float64, 0.0, "float32"),
    (np.float32, np.nan, "finite and ordered"),
    (np.float32, 0.5, "finite and ordered"),
])
def test_packing_requires_validated_primitive_bounds(dtype, x, error):
    pytest.importorskip("warp")
    from sengi.bvh.device_tree import pack_built_tree
    from sengi.primitives.points import Points2

    primitive = Points2()
    data = primitive.data([[0., 0.], [2., 0.]])
    lo = np.array([[x, 0, 0], [2, 0, 0]], dtype)
    hi = np.array([[0, 0, 0], [2, 0, 0]], np.float32)
    with pytest.raises(ValueError, match=error):
        pack_built_tree(IndexSpec(primitive), data, _tree(), lo, hi)


@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_built_tree_packs_siblings_and_preserves_leaf_bounds(builder):
    from sengi import bvh
    from sengi.primitives.points import Points2, Points3

    for primitive in (Points2(), Points3()):
        points = np.random.default_rng(42).normal(size=(37, primitive.space.dimension)).astype(np.float32)
        tree = bvh.build(primitive, primitive.data(points), builder=builder,
                         config=bvh.Config(leaf_size_threshold=1)).data.tree
        arrays, _ = validate_tree(tree, len(points))
        left, right = arrays["node_left"], arrays["node_right"]
        branches = arrays["node_leaf_count"] == 0
        assert branches.sum() > 1
        assert np.all(left[branches] % 2 == 0)
        np.testing.assert_array_equal(right[branches], (left[branches] % (len(left) - 1)) + 1)
        leaves = np.flatnonzero(~branches)
        ids = np.asarray(tree.prim_ids)[arrays["node_leaf_offset"][leaves]]
        xyz = primitive.space.embed_points_np(points)[ids]
        np.testing.assert_array_equal(np.asarray(tree.node_lower)[leaves], xyz)
        np.testing.assert_array_equal(np.asarray(tree.node_upper)[leaves], xyz)


@pytest.mark.parametrize("field,position,value,error", [
    ("node_leaf_count", 1, -1, "counts must be nonnegative"),
    ("node_leaf_offset", 2, np.iinfo(np.int32).max, "outside packed"),
    ("node_right", 0, 3, "outside node arrays"),
    ("node_left", 0, 2, "distinct"),
    ("node_right", 2, 1, "cannot have child"),
])
def test_validate_tree_rejects_bad_ranges_before_traversal(field, position, value, error):
    tree = _tree()
    getattr(tree, field)[position] = value
    with pytest.raises(ValueError, match=error):
        validate_tree(tree, 2)


def test_validate_tree_preserves_left_first_postorder_with_strided_input():
    tree = _tree()._replace(node_left=np.array([2, 99, -1, 99, -1], np.int32)[::2],
                            node_right=np.array([1, -1, -1], np.int32))
    _, postorder = validate_tree(tree, 2)
    assert postorder == [2, 1, 0]
