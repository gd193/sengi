"""Computed FP32 crossing and error bounds."""

import numpy as np
import pytest
import warp as wp

from sengi import bvh
from sengi.primitives.segments import Segments2
from sengi.primitives.triangles import Triangles3
from sengi.primitives.triangles.crossings import native_triangle_crossing
from sengi.queries.rays import bind
from sengi.warp.device import configure_query_kernel


@pytest.mark.parametrize("reverse", [False, True])
def test_triangle_shared_vertex_fan(reverse):
    primitive = Triangles3()
    vertices = [[0, 0, 3], [1, 0, 3], [0, 1, 3], [-1, 0, 3], [0, -1, 3]]
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
    if reverse:
        faces = faces[:, ::-1]
    index = bvh.build(primitive, primitive.indexed(vertices, faces),
                      config=bvh.Config(leaf_size_threshold=1))
    # The center is a shared vertex and the other rays are on shared edges.
    origins = np.float32([[0, 0, 0], [0.5, 0, 0], [0, -0.5, 0]])
    directions = np.broadcast_to(np.float32([0, 0, 1]), origins.shape)
    for mode in ("first", "any", "count", "all"):
        args = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(index.data, origins, directions, 3., min_t=3., **args)
        np.testing.assert_array_equal(result[-1], 1)
        if mode in ("first", "all"):
            np.testing.assert_array_equal(result[0], 3.)
            np.testing.assert_array_equal(result[2], 1)
        else:
            np.testing.assert_array_equal(result[0], 1)


@pytest.mark.parametrize("reverse", [False, True])
def test_segment_shared_endpoint_fan(reverse):
    primitive = Segments2()
    a, b = [[3, -1], [3, 0]], [[3, 0], [3, 1]]
    index = bvh.build(primitive, primitive.data(b, a) if reverse else primitive.data(a, b),
                      config=bvh.Config(leaf_size_threshold=1))
    for mode in ("first", "any", "count", "all"):
        args = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(
            index.data, np.float32([0, 0]), np.float32([1, 0]), 3., min_t=3., **args
        )
        np.testing.assert_array_equal(result[-1], 1)
        if mode in ("first", "all"):
            np.testing.assert_array_equal(result[0], 3.)
            np.testing.assert_array_equal(result[2], 1)
        else:
            np.testing.assert_array_equal(result[0], 1)


@wp.func_native("return bvh::cross2(a[0], a[1], b[0], b[1]);")
def _edge(a: wp.vec2, b: wp.vec2) -> float: ...


def test_triangle_projected_edge_antisymmetry():
    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(a: wp.array(dtype=wp.vec2), b: wp.array(dtype=wp.vec2),
                 output: wp.array(dtype=wp.vec2)):
        i = wp.tid()
        output[i] = wp.vec2(_edge(a[i], b[i]), _edge(b[i], a[i]))

    rng = np.random.default_rng(284)
    a = rng.normal(size=(4096, 2)).astype(np.float32)
    b = a * np.float32(0.73)
    b[::2, 0] = np.nextafter(b[::2, 0], np.float32(np.inf))
    query = bind(bvh.IndexSpec(Triangles3()), "first")
    configure_query_kernel(evaluate, query)
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    with wp.ScopedDevice(device):
        output = wp.empty(len(a), dtype=wp.vec2)
        wp.launch(evaluate, len(a), inputs=[wp.array(a, dtype=wp.vec2), wp.array(b, dtype=wp.vec2)],
                  outputs=[output])
        e, reversed_e = output.numpy().T
    assert np.any(e) and np.any(e == 0)
    np.testing.assert_array_equal(e, -reversed_e)


def _gamma(n):
    u = 2.0**-24
    return n * u / (1 - n * u)


@pytest.mark.parametrize("dimension", [2, 3])
def test_computed_ray_time_error_sweep(dimension):
    # Exact projected geometry becomes increasingly ill-conditioned while
    # the ray passes strictly through the interior. All arithmetic is in
    # the normal range.
    rng = np.random.default_rng(116)
    count = 2048
    scale = np.exp2(rng.uniform(-5, 5, (count, 1, 1)))
    conditioning = np.exp2(rng.uniform(-10, 0, (count, 1)))
    time = rng.uniform(2, 10, (count, 1))
    if dimension == 3:
        x = np.broadcast_to([-1., 1., 0.25], (count, 3))
        y = 0.81 * x + conditioning * [-0.5, -0.5, 1.]
        direction = rng.uniform(-0.75, 0.75, (count, 3))
        direction[:, 2] = 1.
        primitive = Triangles3()
    else:
        x = conditioning * [-1., 1.]
        direction = rng.uniform(-0.75, 0.75, (count, 2))
        direction[:, 1] = 1.
        primitive = Segments2()
    depth = time + rng.uniform(-0.5, 0.5, (count, dimension))
    projected = (x, y) if dimension == 3 else (x,)
    original = np.stack(
        [p + direction[:, i, None] * depth for i, p in enumerate(projected)] + [depth], axis=-1
    )
    vertices = np.float32(original * scale)
    directions = np.float32(direction * scale[:, 0, :])
    points = vertices.astype(np.float64)
    ray = directions.astype(np.float64)
    z = points[..., -1]
    shear = ray[:, :-1] / ray[:, -1:]
    product = z[..., None] * shear[:, None, :]
    p = points[..., :-1] - product
    coordinate_error = _gamma(3) * (np.abs(points[..., :-1]) + np.abs(product))

    if dimension == 3:
        a, b = np.roll(p, -1, axis=1), np.roll(p, -2, axis=1)
        ea, eb = np.roll(coordinate_error, -1, axis=1), np.roll(coordinate_error, -2, axis=1)
        u, v = a[..., 0] * b[..., 1], a[..., 1] * b[..., 0]
        weights = u - v
        product_error = np.sum(
            np.abs(a) * eb[..., ::-1] + ea * np.abs(b[..., ::-1]) + ea * eb[..., ::-1], axis=-1,
        )
        weight_error = product_error + _gamma(2) * (np.abs(u) + np.abs(v) + product_error)
    else:
        weights = p[:, ::-1, 0] * [1, -1]
        weight_error = coordinate_error[:, ::-1, 0]
    depth_error = _gamma(1) * np.abs(z)
    weight_size = np.abs(weights) + weight_error
    depth_size = np.abs(z) + depth_error
    denominator = weights.sum(axis=1) * ray[:, -1]
    numerator = (weights * z).sum(axis=1)
    den_error = np.abs(ray[:, -1]) * (
        weight_error.sum(axis=1) + _gamma(dimension) * weight_size.sum(axis=1)
    )
    num_error = (
        weight_error * np.abs(z) + weight_size * depth_error
        + _gamma(dimension) * weight_size * depth_size
    ).sum(axis=1)
    reference = numerator / denominator
    lower_denominator = np.abs(denominator) - den_error
    assert np.all(lower_denominator > 0)
    bound = (num_error + np.abs(reference) * den_error
             + _gamma(1) * (np.abs(numerator) + num_error)) / lower_denominator

    prepare = primitive.space.prepare_ray
    if dimension == 3:
        @wp.kernel(module="unique", enable_backward=False)
        def evaluate(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3),
                     c: wp.array(dtype=wp.vec3), direction: wp.array(dtype=wp.vec3),
                     output: wp.array(dtype=wp.vec2)):
            i = wp.tid()
            frame = wp.static(prepare)(wp.vec3(0.), direction[i])
            output[i] = native_triangle_crossing(frame, 0., wp.inf, a[i], b[i], c[i], False, True)
    else:
        data_type, intersect = primitive.data_type, primitive.ray.intersect

        @wp.kernel(module="unique", enable_backward=False)
        def evaluate(a: wp.array(dtype=wp.vec2), b: wp.array(dtype=wp.vec2),
                     direction: wp.array(dtype=wp.vec2), output: wp.array(dtype=wp.vec2)):
            i = wp.tid()
            data = data_type()
            data.a = a
            data.b = b
            frame = wp.static(prepare)(wp.vec2(0.), direction[i])
            output[i] = wp.static(intersect)(frame, 0., wp.inf, data, i, False, True)

    configure_query_kernel(evaluate, bind(bvh.IndexSpec(primitive), "first"))
    vec = primitive.space.point_type
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    with wp.ScopedDevice(device):
        args = [wp.array(vertices[:, i, :].copy(), dtype=vec) for i in range(dimension)]
        args.append(wp.array(directions, dtype=vec))
        output = wp.empty(count, dtype=wp.vec2)
        wp.launch(evaluate, count, inputs=args, outputs=[output])
        actual, flags = output.numpy().T
    np.testing.assert_array_equal(flags, 1)
    assert np.all(np.abs(actual - reference) <= bound)


@pytest.mark.parametrize("dimension", [2, 3])
def test_computed_zero_determinant_has_no_crossing(dimension):
    # The first primitive is coplanar with the ray. The second has zero
    # area (a coincident segment in 2D).
    if dimension == 3:
        primitive = Triangles3()
        data = primitive.indexed(
            [[1, 0, 0], [1, 0, 2], [-1, 0, 2], [0, 0, 1], [1, 1, 2], [2, 2, 3]],
            [[0, 1, 2], [3, 4, 5]],
        )
    else:
        primitive = Segments2()
        data = primitive.data([[0, 1], [0, 2]], [[0, 2], [0, 2]])
    index = bvh.build(primitive, data)
    direction = np.zeros(dimension, np.float32)
    direction[-1] = 1
    for mode in ("first", "any", "count", "all"):
        args = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(index.data, np.zeros_like(direction), direction, 4., **args)
        np.testing.assert_array_equal(result[-1], 0)


@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_grazing_triangle_time_clamps_to_primitive_slabs(builder):
    # This triangle lies on x=0.5. All three computed edges have strict,
    # matching signs, yet their interpolated time is about 1.0104104.
    # The x slab ends at t=1 before independent endpoint padding.
    vertices = np.float32([
        [0.5, 0.067916356, 1.044141531],
        [0.5, -0.085517772, 0.944418609],
        [0.5, 0.810198724, 1.526580334],
        [2., 4., 1.], [2., 5., 1.], [2., 4., 2.],
    ])
    primitive = Triangles3()
    origin, direction = np.float32([0, 0, 0]), np.float32([0.5, 0, 1])
    raw = primitive.indexed(vertices, [[0, 1, 2], [3, 4, 5]])
    time = np.float32(1 + 2.0**-21)
    for leaf_size in (1, 4):
        index = bvh.build(primitive, raw, builder=builder,
                          config=bvh.Config(leaf_size_threshold=leaf_size))
        for mode in ("first", "any", "count", "all"):
            args = {"max_hits": 1} if mode == "all" else {}
            query = bind(index.spec, mode)
            result = query(index.data, origin, direction, time, min_t=time, **args)
            np.testing.assert_array_equal(result[-1], 1)
            if mode in ("first", "all"):
                np.testing.assert_array_equal(result[0], time)
                np.testing.assert_array_equal(result[1], 0)
            missed = query(index.data, origin, direction, np.float32(1.0104104),
                           min_t=np.float32(1.0104104), **args)
            np.testing.assert_array_equal(missed[-1], 0)


def test_rounded_edge_hit_with_empty_primitive_slabs():
    # Two rounded zero edges pass top-left ownership, but the entire
    # primitive lies on the other side of a parallel x slab.
    primitive = Triangles3()
    vertices = np.float32([
        [1.8633641, -3.1166627, 1],
        [0.15259409, -0.25522888, 1],
        [1.1889945, -1.9887122, 1],
    ])
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    for mode in ("first", "any", "count", "all"):
        args = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(
            index.data, np.zeros(3, np.float32), np.float32([0, 0, 1]), 2., **args
        )
        np.testing.assert_array_equal(result[-1], 0)


def test_release_wrong_quotient_fixture_has_zero_computed_determinant():
    # The real vertex event is at t=3. The old independent FP64 plane
    # determinants returned 1/3 here. The two products of the opposite
    # edge round to the same FP32 value in the sheared frame.
    direction = np.array([2**20 - 1, 2**20, 2**20 - 3], np.int64)
    m = 100339
    a = 3 * direction
    b = a + direction + [m, m, 2 * m - 1]
    c = a + 2 * direction + [m + 1, m + 1, 2 * m + 1]
    primitive = Triangles3()
    index = bvh.build(primitive, primitive.indexed([a, b, c], [[0, 1, 2]]))
    for mode in ("first", "any", "count", "all"):
        args = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(
            index.data, np.zeros(3, np.float32), direction.astype(np.float32), **args
        )
        np.testing.assert_array_equal(result[-1], 0)


def test_segment_time_clamps_to_primitive_slab_entry():
    # The depth interpolation cancels terms near 5e11 and returns about
    # 0.190006. The x slab starts at 0.2 before endpoint padding.
    primitive = Segments2()
    index = bvh.build(primitive, primitive.data([[0.1, -1e6]], [[0.1, 1e6]]))
    origin, direction = np.float32([0, 0]), np.float32([0.5, 1])
    time = np.float32(float(np.float32(0.2)) * (1 - 2.0**-21))
    for mode in ("first", "any", "count", "all"):
        args = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(
            index.data, origin, direction, time, min_t=time, **args
        )
        np.testing.assert_array_equal(result[-1], 1)
        if mode in ("first", "all"):
            np.testing.assert_array_equal(result[0], time)
