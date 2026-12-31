"""SAH and Morton construction feed the same binary Warp traversal."""
import jax
import numpy as np
import pytest

from sengi import bvh

wp = pytest.importorskip("warp")

from sengi.bvh import Config
from sengi.geometry.space import Space2
from sengi.primitives.points import Points2, Points3
from sengi.warp import sort


@pytest.mark.parametrize("device_name,gpu_count", [("cpu", 0), ("cuda:0", 1), ("cuda:1", 2)])
def test_raw_lbvh_uses_active_warp_device_with_jax_platform_selector(device_name, gpu_count, monkeypatch):
    if wp.get_cuda_device_count() < gpu_count:
        pytest.skip(f"requires {gpu_count} visible CUDA GPUs")
    device = wp.get_device(device_name)
    encode = sort.morton_keys_device

    def encode_on_build_device(space, points):
        assert points.device == device
        return encode(space, points)

    monkeypatch.setattr(sort, "morton_keys_device", encode_on_build_device)
    platform = "gpu" if wp.is_cuda_available() else "cpu"
    with wp.ScopedDevice(device), jax.default_device(platform):
        points = jax.numpy.array([[2., 0.], [0., 0.], [1., 0.], [0., 0.]], dtype=np.float32)
        payload = bvh.build_lbvh(points, points, Config(leaf_size_threshold=1), space=Space2())
    assert payload.prim_ids.device == points.device
    np.testing.assert_array_equal(payload.prim_ids, [1, 3, 2, 0])


def test_lbvh_duplicate_morton_codes_and_leaf_sizes():
    primitive = Points2()
    # Repeated codes span more than one leaf and share the tree with other codes.
    vertices = np.repeat([[1., 2.], [-3., 2.], [10., 2.]], [11, 5, 7], axis=0)
    source = primitive.data(vertices)
    tree, _ = bvh.build(primitive, source, config=Config(leaf_size_threshold=2), builder="lbvh").data
    np.testing.assert_array_equal(np.sort(tree.prim_ids), np.arange(len(vertices)))
    assert int(tree.node_leaf_count.max()) == 2
    np.testing.assert_array_equal(tree.node_lower[0], [-3., 2., 0.])
    np.testing.assert_array_equal(tree.node_upper[0], [10., 2., 0.])


def test_lbvh_orders_centroids_in_a_small_float32_box():
    primitive = Points3()
    config = Config(leaf_size_threshold=1)
    source = primitive.data([[1e-29, 0., 0.], [-1e-29, 0., 0.], [0., 0., 0.]])
    tree, _ = bvh.build(primitive, source, config=config, builder="lbvh").data
    np.testing.assert_array_equal(tree.prim_ids, [1, 2, 0])


@pytest.mark.parametrize("builder", ["lbvh", "sah"])
def test_empty_and_singleton(builder):
    primitive = Points2()
    for count in (0, 1):
        tree, _ = bvh.build(primitive, primitive.data(np.zeros((count, 2))), builder=builder).data
        assert tree.node_lower.shape == (count, 3)
        assert tree.packed_nodes.shape == (count, 2, 4)
        np.testing.assert_array_equal(tree.prim_ids, np.arange(count))
        np.testing.assert_array_equal(tree.node_leaf_count, np.ones(count))


def test_unknown_builder():
    primitive = Points2()
    with pytest.raises(ValueError, match="builder"):
        bvh.build(primitive, primitive.data([[0., 0.]]), builder="unknown")


@pytest.mark.parametrize("builder", ["lbvh", "sah"])
def test_packed_node_records(builder):
    primitive = Points3()
    source = primitive.data(np.arange(30, dtype=np.float32).reshape(10, 3))
    tree, _ = bvh.build(primitive, source, config=Config(leaf_size_threshold=2), builder=builder).data
    records = np.asarray(tree.packed_nodes)
    np.testing.assert_array_equal(records[:, 0, :3], tree.node_lower)
    np.testing.assert_array_equal(records[:, 1, :3], tree.node_upper)

    words = records[:, :, 3].view(np.uint32)
    leaves = np.asarray(tree.node_leaf_count) > 0
    np.testing.assert_array_equal(words[~leaves, 0], tree.node_left[~leaves])
    np.testing.assert_array_equal(words[~leaves, 1], tree.node_right[~leaves])
    start = np.asarray(tree.node_leaf_offset)[leaves].astype(np.uint32)
    stop = start + np.asarray(tree.node_leaf_count)[leaves].astype(np.uint32)
    np.testing.assert_array_equal(words[leaves, 0], start | np.uint32(0x80000000))
    np.testing.assert_array_equal(words[leaves, 1], stop | np.uint32(0x80000000))


def test_sah_rejects_an_undeclared_measure():
    class InvalidSpace(Space2):
        sah_measure = "volume"

    class InvalidPoints(Points2):
        space = InvalidSpace()

    primitive = InvalidPoints()
    with pytest.raises(TypeError, match="sah_measure"):
        bvh.build(primitive, primitive.data([[0., 0.]]))


@pytest.mark.parametrize("builder", ["sah", "lbvh", "raw_lbvh"])
def test_custom_embedding_preserves_enclosure_and_rejects_nan(builder):
    class LiftedSpace(Space2):
        def embed_points_np(self, points):
            xyz = super().embed_points_np(points).astype(np.float64)
            xyz[:, 2] = np.where(points[:, 0] < 0, np.nan, 0.1)
            return xyz

    class LiftedPoints(Points2):
        space = LiftedSpace()

    primitive = LiftedPoints()

    def build(points):
        if builder == "raw_lbvh":
            return bvh.build_lbvh(points, points, space=primitive.space)
        return bvh.build(primitive, primitive.data(points), builder=builder).data.tree

    tree = build([[0., 0.]])
    assert float(tree.node_lower[0, 2]) < 0.1 < float(tree.node_upper[0, 2])
    with pytest.raises(ValueError, match="finite and ordered"):
        build([[-1., 0.], [1., 0.]])
