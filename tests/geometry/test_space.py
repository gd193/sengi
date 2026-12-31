"""Host and device coordinate operations preserve the padded BVH conventions."""
import numpy as np
import pytest
wp = pytest.importorskip("warp")

from sengi.geometry.space import Space2, Space3


@pytest.mark.parametrize("space", [Space2(), Space3()])
def test_host_embedding_and_sah_measure(space):
    point = np.arange(space.point_shape[0], dtype=np.float64)[None, :]
    packed = space.embed_points_np(point)
    assert packed.dtype == point.dtype
    np.testing.assert_array_equal(packed[:, :point.shape[1]], point)
    np.testing.assert_array_equal(packed[:, point.shape[1]:], 0)
    assert space.embed_points_np(point[:0]).shape == (0, 3)

    assert space.sah_measure == ("perimeter" if point.shape[1] == 2 else "surface_area")


def test_sah_measures_choose_different_splits_for_the_same_embedding():
    from sengi import bvh
    from sengi.primitives import Points2, Points3

    xy = np.array([[6, 2], [0, 2], [3, 6], [3, 0], [2, 4], [6, 5]], np.float32)
    # Minimum perimeter cost isolates the two rightmost points. Minimum
    # area cost separates the bottom three from the top three.
    for primitive, points, expected in (
        (Points2(), xy, [1, 2, 3, 4, 0, 5]),
        (Points3(), np.pad(xy, ((0, 0), (0, 1))), [0, 1, 3, 2, 4, 5]),
    ):
        tree = bvh.build(primitive, primitive.data(points),
                         config=bvh.Config(leaf_size_threshold=5)).data.tree
        np.testing.assert_array_equal(tree.prim_ids, expected)


@pytest.mark.parametrize("axis", range(3))
def test_degenerate_spatial_sah_parent_uses_length_for_its_children(axis):
    from sengi import bvh

    for direction in (np.eye(3, dtype=np.float32)[axis], np.full(3, 1.e-30, np.float32)):
        # In both cases area is zero in FP32. Length favors the wide gap.
        points = np.array([4, 0, 3, 1], np.float32)[:, None] * direction
        tree = bvh.build_sah(points, points, bvh.Config(leaf_size_threshold=2))
        np.testing.assert_array_equal(tree.prim_ids, [1, 3, 0, 2])
        np.testing.assert_array_equal(tree.node_leaf_count, [0, 2, 2])


@pytest.mark.parametrize("space", [Space2(), Space3()])
def test_device_space_operations(space):
    Pair = space.point_pair_type
    row, embed, project = space.point_pair_row, space.embed_point, space.project_point
    embed_direction = space.embed_direction
    prepare, valid, intersect = space.prepare_ray, space.valid_ray, space.ray_box.intersect
    score, classify = space.conservative_box_score, space.positive_x_ray_overlaps_box

    @wp.kernel(module="unique", enable_backward=False)
    def check(pairs: wp.array(dtype=Pair), out: wp.array2d(dtype=float),
              points: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        pair = pairs[i]
        origin = wp.static(row)(pair, 0)
        direction = wp.static(row)(pair, 1)
        ray = wp.static(prepare)(origin, direction)
        lower, upper = wp.vec3(0.0), wp.vec3(1.0, 1.0, 0.0)
        hit = wp.static(intersect)(ray, lower, upper, 0.0, 1.0)
        points[i] = wp.static(embed)(wp.static(project)(ray.origin))
        directions[i] = wp.static(embed_direction)(direction)
        out[i, 0] = wp.static(score)(origin, lower, upper)
        out[i, 1] = float(wp.static(classify)(origin, lower, upper))
        out[i, 2] = hit[1]
        out[i, 3] = float(wp.static(valid)(origin, direction, 0.0, 1.0, -1, 1, False, True))
        out[i, 4] = float(ray.dominant_axis)
        out[i, 5] = float(ray.fast)
        out[i, 6] = ray.shear[0]
        out[i, 7] = ray.shear[1]

    # Closed cap and transverse box face, tied dominant axes, tiny components,
    # an origin inside the box, and an invalid zero direction.
    pairs3 = np.array([
        [[-1, 1, 0], [1, 0, 0]],
        [[-1, -1, 0], [1, 1, 0]],
        [[-1, 1, 0], [1, 1.e-25, 0]],
        [[0.5, 0.5, 0], [1, 1, 0]],
        [[-1, 1, 0], [0, 0, 0]],
        [[-1, 1, 2], [1, 0, 0]],
    ], np.float32)
    width = space.point_shape[0]
    pairs = np.ascontiguousarray(pairs3[:, :, :width])
    with wp.ScopedDevice(wp.get_preferred_device()):
        out = wp.empty((len(pairs), 8), dtype=float)
        points = wp.empty(len(pairs), dtype=wp.vec3)
        directions = wp.empty_like(points)
        wp.set_module_options({"extra_build_options": space.native.to_build_options()},
                              module=check.module)
        wp.launch(check, len(pairs), inputs=[wp.array(pairs, dtype=Pair)], outputs=[out, points, directions])
        actual = out.numpy()
        np.testing.assert_array_equal(points.numpy(), space.embed_points_np(pairs[:, 0, :]))
        np.testing.assert_array_equal(directions.numpy(), pairs3[:, 1, :])
    scores = [1, 2, 1, 0, 1, 1 if width == 2 else 5]
    np.testing.assert_array_equal(actual[:, 0], scores)
    np.testing.assert_array_equal(actual[:, 1], [1, 0, 1, 1, 1, width == 2])
    np.testing.assert_array_equal(actual[:, 2], [1, 1, 0, 1, 0, width == 2])
    np.testing.assert_array_equal(actual[:, 3], [1, 1, 1, 1, 0, 1])
    np.testing.assert_array_equal(actual[:, 4], 0)
    np.testing.assert_array_equal(actual[:, 5], [0, width == 2, 0, width == 2, 0, 0])
    np.testing.assert_array_equal(actual[[0, 1, 2, 3, 5], 6:], np.array([
        [0, 0], [1, 0], [1.e-25, 0], [1, 0], [0, 0],
    ], dtype=np.float32))


@pytest.mark.parametrize("space", [Space2(), Space3()])
def test_ray_box_signed_padding_and_overflow(space):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    Point = space.point_type
    prepare, intersect = space.prepare_ray, space.ray_box.intersect

    @wp.kernel(module="unique", enable_backward=False)
    def check(origins: wp.array(dtype=Point), directions: wp.array(dtype=Point),
              lower: wp.array(dtype=wp.vec3), upper: wp.array(dtype=wp.vec3),
              caps: wp.array(dtype=wp.vec2), results: wp.array(dtype=wp.vec2)):
        i = wp.tid()
        ray = wp.static(prepare)(origins[i], directions[i])
        results[i] = wp.static(intersect)(ray, lower[i], upper[i], caps[i][0], caps[i][1])

    eps = np.finfo(np.float32).eps
    # Invert narrow intervals by one and seventeen ULPs at negative t. Then
    # exercise both signs of endpoint overflow and both signed-zero slabs.
    origins = [[0, 0, 0]] * 3 + [[2e38, 0, 0]] + [[0, 0, 0]] * 2
    directions = [[1, 1, 1]] * 2 + [[1e-20, 1, 1], [1, 1, 1],
                                   [1, -0.0, -0.0], [1, -0.0, 0.0]]
    lower = [[-1 - eps, -1, -1.5], [-1 - 17 * eps, -1, -1.5],
             [1e20, 0, 0], [-3e38, 0, 0], [1, 0, 0], [1, 1, 0]]
    upper = [lower[0][:2] + [-0.5], lower[1][:2] + [-0.5],
             [2e20, 1, 1], [-2e38, 1, 1], [1, 1, 1], [1, 2, 1]]
    caps = [[-2, 0]] * 2 + [[0, 10]] * 4
    # The reduced entry is finite, but its padded ordering key is -inf.
    largest = np.finfo(np.float32).max
    origins.append([0, 0, 0])
    directions.append([1, 1, 1])
    lower.append([-largest, -largest, -largest])
    upper.append(lower[-1])
    caps.append([-largest, 0])
    width = space.point_shape[0]
    wp.set_module_options({"extra_build_options": space.native.to_build_options()}, module=check.module)
    with wp.ScopedDevice("cuda:0"):
        output = wp.empty(len(caps), dtype=wp.vec2)
        wp.launch(check, len(caps), inputs=[
            wp.array(np.array(origins, np.float32)[:, :width].copy(), dtype=Point),
            wp.array(np.array(directions, np.float32)[:, :width].copy(), dtype=Point),
            wp.array(lower, dtype=wp.vec3),
            wp.array(upper, dtype=wp.vec3),
            wp.array(caps, dtype=wp.vec2),
        ], outputs=[output])
        actual = output.numpy()
    np.testing.assert_array_equal(actual[:, 1], [1, 0, 1, 1, 1, 0, 1])
    np.testing.assert_array_equal(actual[2:4, 0], [0, 0])
    assert actual[-1, 0] == -np.inf


@pytest.mark.parametrize(("space", "coordinates"), [
    (Space2(), (4096.0, 1.25)),
    (Space3(), (4096.0, 0.0, 1.25)),
])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_conservative_box_score_rounds_below_nearest_float(space, coordinates, device):
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    Vec, score = space.point_type, space.conservative_box_score

    @wp.kernel(module="unique", enable_backward=False)
    def check(query: Vec, output: wp.array(dtype=float)):
        output[0] = wp.static(score)(query, wp.vec3(0.0), wp.vec3(0.0))

    wp.set_module_options({"extra_build_options": space.native.to_build_options()}, module=check.module)
    with wp.ScopedDevice(device):
        output = wp.empty(1, dtype=float)
        wp.launch(check, 1, inputs=[Vec(*coordinates)], outputs=[output])
        actual = output.numpy()[0]

    exact = sum(coordinate**2 for coordinate in coordinates)
    assert exact == 16_777_217.5625
    assert np.float32(exact) == 16_777_218.0
    # The CPU implementation steps toward zero after each operation.
    expected = 16_777_214.0 if device == "cpu" else 16_777_216.0
    assert actual == expected
