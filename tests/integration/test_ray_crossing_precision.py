"""Computed FP32 crossing and error bounds."""

import numpy as np
import pytest
import warp as wp

from sengi.util.precision import CFP32, FP32
from sengi import bvh
from sengi.primitives.planar_quads import PlanarQuads3
from sengi.primitives.segments import Segments2
from sengi.primitives.triangles import Triangles3
from sengi.queries.rays import bind
from sengi.warp.device import configure_query_kernel


@pytest.mark.parametrize("reverse", [False, True])
def test_unfolded_triangle_fan_has_one_owner(reverse):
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


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_triangle_projected_edge_error(arithmetic):
    @wp.func_native(f"""
        using A = {arithmetic.native_type};
        const auto edge = A::cross2(bvh::lift2<bvh::Fp32>(a), bvh::lift2<bvh::Fp32>(b));
        return bvh::round_value<bvh::Round::nearest>(edge);
    """)
    def edge_value(a: wp.vec2, b: wp.vec2) -> float: ...

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(a: wp.array(dtype=wp.vec2), b: wp.array(dtype=wp.vec2),
                 output: wp.array(dtype=wp.vec2)):
        i = wp.tid()
        output[i] = wp.vec2(edge_value(a[i], b[i]), edge_value(b[i], a[i]))

    rng = np.random.default_rng(284)
    a = rng.normal(size=(4096, 2)).astype(np.float32)
    b = a * np.float32(0.73)
    b[::2, 0] = np.nextafter(b[::2, 0], np.float32(np.inf))
    k = 2.**-23
    a[:2] = [[1+k, 1], [1+k, 1]]
    b[:2] = [[.25*(1+2*k), .25*(1+k)], [1+k, 1]]
    query = bind(bvh.IndexSpec(Triangles3()), "first", arithmetic=arithmetic)
    configure_query_kernel(evaluate, query)
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    with wp.ScopedDevice(device):
        output = wp.empty(len(a), dtype=wp.vec2)
        wp.launch(evaluate, len(a), inputs=[wp.array(a, dtype=wp.vec2), wp.array(b, dtype=wp.vec2)],
                  outputs=[output])
        e, reversed_e = output.numpy().T
    if arithmetic is FP32:
        xy = a[:, 0].astype(np.float64) * b[:, 1]
        yx = a[:, 1].astype(np.float64) * b[:, 0]
        exact = xy - yx
        bound = _gamma(2) * (np.abs(xy) + np.abs(yx))
        assert np.all(np.abs(e - exact) <= bound)
        assert np.all(np.abs(reversed_e + exact) <= bound)
    else:
        np.testing.assert_array_equal(e, -reversed_e)
        np.testing.assert_array_equal(e[:2], [k*k/4, 0.])


def _gamma(n):
    u = 2.0**-24
    return n * u / (1 - n * u)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_computed_ray_time_error_sweep(dimension, arithmetic):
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
    origin = rng.uniform(-2, 2, (count, 1, dimension))
    if dimension == 2:
        # Keep a slice near the old endpoint times, with resolved sides
        # on either side of the ray so the error bound applies.
        endpoint_count = 16
        direction[:endpoint_count] = [1. - 2.**-19, 1.]
        near_time = 1. + np.ldexp(np.tile([3., 7.], 8), -np.arange(10, 26))
        depth[:endpoint_count, 0] = near_time
        depth[:endpoint_count, 1] = 2. + 2.**-19
        x[:endpoint_count] = [-2.**-13, 2.**-8]
        origin[:endpoint_count, 0] = -direction[:endpoint_count]
    projected = (x, y) if dimension == 3 else (x,)
    original = np.stack(
        [p + direction[:, i, None] * depth for i, p in enumerate(projected)] + [depth], axis=-1
    )
    vertices = np.float32((original + origin) * scale)
    origins = np.float32((origin * scale)[:, 0, :])
    directions = np.float32(direction * scale[:, 0, :])
    # Compute the analytic bound in the canonical frame, then permute
    # dominant axes and reflect the directions for the device calls.
    points = vertices.astype(np.float64) - origins[:, None, :]
    ray = directions.astype(np.float64)
    z = points[..., -1]
    shear = ray[:, :-1] / ray[:, -1:]
    product = z[..., None] * shear[:, None, :]
    p = points[..., :-1] - product
    # FP32 includes the approximate prepared division. CFP32 uses the
    # pair/float quotient (3u²) and a compensated multiply-add (<9u²).
    u_round = 2.0**-24
    coordinate_factor = _gamma(7) if arithmetic is FP32 else 16 * u_round**2
    coordinate_error = coordinate_factor * (np.abs(points[..., :-1]) + np.abs(product))

    if dimension == 3:
        a, b = np.roll(p, -1, axis=1), np.roll(p, -2, axis=1)
        ea, eb = np.roll(coordinate_error, -1, axis=1), np.roll(coordinate_error, -2, axis=1)
        u, v = a[..., 0] * b[..., 1], a[..., 1] * b[..., 0]
        weights = u - v
        product_error = np.sum(
            np.abs(a) * eb[..., ::-1] + ea * np.abs(b[..., ::-1]) + ea * eb[..., ::-1], axis=-1,
        )
        cross_factor = _gamma(2) if arithmetic is FP32 else 9 * u_round**2
        weight_error = product_error + cross_factor * (np.abs(u) + np.abs(v) + product_error)
    else:
        weights = p[:, ::-1, 0] * [1, -1]
        weight_error = coordinate_error[:, ::-1, 0]
    depth_error = (u_round if arithmetic is FP32 else 0.) * np.abs(z)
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
             + _gamma(4 if arithmetic is FP32 else 1) * (np.abs(numerator) + num_error)) / lower_denominator

    flip = np.arange(count) % 2 == 0
    vertices[flip, :, -1] *= -1
    origins[flip, -1] *= -1
    directions[flip, -1] *= -1
    reverse = np.arange(count) % 4 < 2
    vertices[reverse] = vertices[reverse, ::-1, :]
    for axis in range(dimension):
        rotate = np.arange(count) // 4 % dimension == axis
        vertices[rotate] = np.roll(vertices[rotate], axis + 1, axis=-1)
        origins[rotate] = np.roll(origins[rotate], axis + 1, axis=-1)
        directions[rotate] = np.roll(directions[rotate], axis + 1, axis=-1)

    prepare = primitive.space.prepare_ray
    data_type, intersect = primitive.data_type, primitive.ray.specialize(arithmetic).intersect
    if dimension == 3:
        @wp.kernel(module="unique", enable_backward=False)
        def evaluate(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3),
                     c: wp.array(dtype=wp.vec3), origin: wp.array(dtype=wp.vec3),
                     direction: wp.array(dtype=wp.vec3),
                     output: wp.array(dtype=wp.vec2)):
            i = wp.tid()
            frame = wp.static(prepare)(origin[i], direction[i])
            data = data_type()
            data.a = a
            data.b = b
            data.c = c
            output[i] = wp.static(intersect)(frame, 0., wp.inf, data, i, False, True)
    else:

        @wp.kernel(module="unique", enable_backward=False)
        def evaluate(a: wp.array(dtype=wp.vec2), b: wp.array(dtype=wp.vec2),
                     origin: wp.array(dtype=wp.vec2), direction: wp.array(dtype=wp.vec2),
                     output: wp.array(dtype=wp.vec2)):
            i = wp.tid()
            data = data_type()
            data.a = a
            data.b = b
            frame = wp.static(prepare)(origin[i], direction[i])
            output[i] = wp.static(intersect)(frame, 0., wp.inf, data, i, False, True)

    configure_query_kernel(evaluate, bind(bvh.IndexSpec(primitive), "first", arithmetic=arithmetic))
    vec = primitive.space.point_type
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    with wp.ScopedDevice(device):
        args = [wp.array(vertices[:, i, :].copy(), dtype=vec) for i in range(dimension)]
        args.extend([wp.array(origins, dtype=vec), wp.array(directions, dtype=vec)])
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
    # This nearly edge-on triangle lies on x=0.5. Cancellation in the
    # projected edges can move the interpolated time. The x slab is at
    # t=1 before independent endpoint padding.
    vertices = np.float32([
        [0.5, 0.067916356, 1.044141531],
        [0.5, -0.085517772, 0.944418609],
        [0.5, 0.810198724, 1.526580334],
        [2., 4., 1.], [2., 5., 1.], [2., 4., 2.],
    ])
    primitive = Triangles3()
    origin, direction = np.float32([0, 0, 0]), np.float32([0.5, 0, 1])
    raw = primitive.indexed(vertices, [[0, 1, 2], [3, 4, 5]])
    for leaf_size in (1, 4):
        index = bvh.build(primitive, raw, builder=builder,
                          config=bvh.Config(leaf_size_threshold=leaf_size))
        hit = bind(index.spec, "first")(index.data, origin, direction, 2.)
        np.testing.assert_array_equal(hit[-1], 1)
        time = np.float32(hit[0])
        assert 1 - 2.0**-21 <= time <= 1 + 2.0**-21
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


def test_computed_hit_with_empty_primitive_slabs():
    # The x/z shear is 2**-160 and rounds to zero. The computed projection
    # contains the ray strictly inside the first triangle, but its exact
    # x slab ends at t=0.5 while its z slab begins at t=1.
    primitive = Triangles3()
    s, z = 2.**-61, 2.**100
    direction = np.float32([2*s, 0, z])
    vertices = np.float32([
        [-s, -1, z], [s, -1, z], [0, 1, z],
        [2*s, 2, z], [4*s, 2, z], [2*s, 3, z],
    ])
    # The decoy expands the shared leaf's box to admit the ray. The root
    # slab test cannot mask a missing primitive veto.
    index = bvh.build(
        primitive, primitive.indexed(vertices, [[0, 1, 2], [3, 4, 5]]),
        config=bvh.Config(leaf_size_threshold=2),
    )
    np.testing.assert_array_equal(index.data.tree.node_leaf_count, [2])
    for mode in _RAY_MODES:
        args = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(
            index.data, np.zeros(3, np.float32), direction, 2., **args,
        )
        np.testing.assert_array_equal(result[-1], 0)


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_ray_near_unresolved_vertex_weight(arithmetic):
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
    # The sheared vertex can move under either arithmetic since the
    # prepared shear is binary32. A qualifying event is inside the
    # primitive slab, hence its time is near the lower face depth.
    time, face, hit, status = bind(index.spec, "first", arithmetic=arithmetic)(
        index.data, np.zeros(3, np.float32), direction.astype(np.float32), 3.25, min_t=2.75)
    assert status in (0, 1)
    if hit:
        assert face == 0
        np.testing.assert_allclose(time, 3., rtol=2.0**-20, atol=0.)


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


_RAY_MODES = ("first", "any", "count", "all")
_CUDA_REQUIRED = pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")


@_CUDA_REQUIRED
@pytest.mark.parametrize("scale_power", [40, 41])
@pytest.mark.parametrize("closed_mesh", [False, True])
def test_triangle_depth_interpolation_at_large_finite_scale(scale_power, closed_mesh):
    primitive = Triangles3()
    vertices = np.float32([[-1, -1, 1], [1, -1, 1], [0, 1, 1], [0, 0, 3]])
    faces = [[0, 1, 2]]
    if closed_mesh:
        faces.extend([[0, 3, 1], [1, 3, 2], [2, 3, 0]])
    scale = np.float32(2.**scale_power)
    index = bvh.build(primitive, primitive.indexed(vertices * scale, faces))
    _assert_isolated_hit(index, [0, 0, 0], np.float32([0, 0, 1]) * scale, 1.)


@_CUDA_REQUIRED
@pytest.mark.parametrize("scale_power", [60, 61])
def test_segment_depth_interpolation_at_large_finite_scale(scale_power):
    primitive = Segments2()
    scale = np.float32(2.**scale_power)
    index = bvh.build(primitive, primitive.data([[scale, -scale]], [[scale, scale]]))
    _assert_isolated_hit(index, [0, 0], np.float32([1, 0]) * scale, 1.)


@_CUDA_REQUIRED
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_interpolation_preserves_a_small_weight(dimension, reverse):
    # The small weight is the sole contributor to the depth numerator.
    # The broad primitive slabs include zero. All terms remain finite.
    huge = 2.**118
    if dimension == 3:
        primitive = Triangles3()
        vertices = np.float32([[2.**-30, -1, 0], [2.**-30, 1, 0], [-huge, 0, huge]])
        data = primitive.indexed(vertices, [[2, 1, 0] if reverse else [0, 1, 2]])
        direction, time = [0, 0, 2.**-30], 1.
    else:
        primitive = Segments2()
        vertices = np.float32([[0, -2.**-25], [huge, huge]])
        if reverse:
            vertices = vertices[::-1]
        data = primitive.data(vertices[:1], vertices[1:])
        direction, time = [2, 0], 2.**-26
    _assert_isolated_hit(bvh.build(primitive, data), np.zeros(dimension), direction, time)


@_CUDA_REQUIRED
@pytest.mark.parametrize("scale_power", [122, 123])
def test_segment_interpolation_at_large_weight_exponents(scale_power):
    primitive = Segments2()
    scale = 2.**scale_power
    # The slab spans [0.5, 1]. Its clamp cannot turn a zero quotient into
    # the expected time.
    index = bvh.build(primitive, primitive.data([[1, -scale]], [[2, scale]]))
    _assert_isolated_hit(index, [0, 0], [2, 0], .75)


@_CUDA_REQUIRED
def test_interpolation_on_a_tiny_signed_direction():
    primitive = Segments2()
    scale = 2.**118
    index = bvh.build(primitive, primitive.data([[-15, -scale]], [[17, scale]]))
    _assert_isolated_hit(index, [0, 0], [2.**-125, 0], 2.**125, modes=("count", "all"))


def _assert_isolated_hit(index, origin, direction, time, modes=_RAY_MODES, arithmetic=FP32):
    origin, direction = np.float32(origin), np.float32(direction)
    for mode in modes:
        query = bind(index.spec, mode, arithmetic=arithmetic)
        args = {"max_hits": 1} if mode == "all" else {}
        for lower, upper in [(.75 * time, 1.25 * time), (time, time)]:
            result = query(index.data, origin, direction, upper, min_t=lower, **args)
            np.testing.assert_array_equal(result[-1], 1)
            if mode in ("first", "all"):
                np.testing.assert_array_equal(result[0], time)
                np.testing.assert_array_equal(result[2], 1)
            else:
                np.testing.assert_array_equal(result[0], 1)


@_CUDA_REQUIRED
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_well_conditioned_near_parallel_crossing_reports_three(dimension, reverse):
    # The projected size transverse to the near-parallel direction is
    # 2**-12, large enough for |D| > ED. The slab spans t=2..4 and
    # cannot turn a wrong quotient into t=3.
    origin = np.float32([2, -1, 4][:dimension])
    direction = np.float32([.5, .25, 1.] if dimension == 3 else [.5, 1.])
    if dimension == 3:
        primitive = Triangles3()
        x = np.float32([-1, 1, 0])
        y = .75 * x + np.float32([-.5, -.5, 1]) * 2.**-12
        vertices = origin + np.float32([2, 4, 3])[:, None] * direction + np.stack(
            [x, y, np.zeros_like(x)], axis=1,
        )
        data = primitive.indexed(vertices, [[2, 1, 0] if reverse else [0, 1, 2]])
    else:
        primitive = Segments2()
        vertices = origin + np.float32([2, 4])[:, None] * direction + np.float32(
            [[-2.**-12, 0], [2.**-12, 0]],
        )
        if reverse:
            vertices = vertices[::-1]
        data = primitive.data(vertices[:1], vertices[1:])
    _assert_isolated_hit(bvh.build(primitive, data), origin, direction, 3.)


@_CUDA_REQUIRED
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("feature", ["edge", "vertex"])
def test_unfolded_tetrahedron_has_one_signed_owner(reverse, feature):
    if feature == "edge":
        k = 2.**-23
        # The two rounded products of edge AC agree. Their exact difference
        # k²/4 determines ABC's orientation and makes it the only owner.
        vertices = [[1+k, 1, 3], [-1-k, -1, 3], [.25*(1+2*k), .25*(1+k), 2], [0, -1, 2]]
        faces = [[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]]
    else:
        # Keep the opposite edge in range for the FMA remainders. The
        # perturbation selects ABC from the three sectors at A.
        scale = 2.**-38
        vertices = [[0, 0, 3], [-scale, scale, 2], [-scale, -scale, 2], [1, 0, 2]]
        faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
    faces = np.array(faces)
    if reverse:
        faces = faces[:, ::-1]
    _assert_triangle_owners(
        np.float32(vertices), faces, [0, 0, 0], [0, 0, 1], (2.75, 3.25),
        3., [0], (-1 if reverse else 1) * (1 if feature == "edge" else -1),
        arithmetic=CFP32 if feature == "edge" else FP32,
    )


@_CUDA_REQUIRED
@pytest.mark.parametrize("reverse", [False, True])
def test_vertex_fan_below_projected_product_range(reverse):
    # This fan has the same topology as the in-range vertex fixture, but
    # ABC's opposite edge is 2**-159 and rounds to zero even with the EFT.
    scale = 2.**-80
    primitive = Triangles3()
    vertices = [[0, 0, 3], [-scale, scale, 2], [-scale, -scale, 2], [1, 0, 2]]
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    index = bvh.build(primitive, primitive.indexed(vertices, faces[:, ::-1] if reverse else faces))
    _assert_range_limit(index, [0, 0, 1], 2.75, 3.25)


@_CUDA_REQUIRED
def test_triangle_above_projected_product_range():
    primitive = Triangles3()
    vertices = np.float32([[-1, -1, 1], [1, -1, 1], [0, 1, 1]])
    for power in (63, 64):
        scale = np.float32(2.**power)
        index = bvh.build(primitive, primitive.indexed(vertices * scale, [[0, 1, 2]]))
        _assert_range_limit(index, [0, 0, scale], .75, 1.25)


@_CUDA_REQUIRED
@pytest.mark.parametrize("case", ["subnormal-denominator", "underflowed-numerator", "both"])
def test_segment_below_time_arithmetic_range(case):
    primitive = Segments2()
    if case == "subnormal-denominator":
        scale, direction, time = 2.**-49, 2.**-101, (5/3)*2.**101
        a, b = [1, -scale], [3, 2*scale]
    else:
        scale = 2.**-149
        direction = 2.**-123 if case == "both" else 1.
        time = .34375 / direction
        a, b = [.25, -scale], [.4375, scale]
    index = bvh.build(primitive, primitive.data([a], [b]))
    modes = ("count", "all") if direction != 1. else _RAY_MODES
    _assert_range_limit(index, [direction, 0], .5*time, 1.5*time, modes=modes)



def _assert_range_limit(index, direction, minimum, maximum, modes=_RAY_MODES):
    # Outside the arithmetic range a miss or an inaccurate time is legal.
    # Successful queries still report a non-NaN time inside the closed cap.
    direction = np.float32(direction)
    for mode in modes:
        args = {"max_hits": 1} if mode == "all" else {}
        result = bind(index.spec, mode)(
            index.data, np.zeros_like(direction), direction, maximum, min_t=minimum, **args,
        )
        assert int(result[-1]) in (0, 1)
        if int(result[-1]) == 1 and mode in ("first", "all"):
            time = np.asarray(result[0]).item()
            assert np.float32(minimum) <= time <= np.float32(maximum)


@_CUDA_REQUIRED
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("feature", ["edge", "vertex"])
@pytest.mark.parametrize("transverse", [False, True], ids=["tangent", "transverse"])
def test_oblique_closed_triangle_mesh_parity(reverse, feature, transverse):
    if feature == "edge":
        vertices = [[-1, 0, 3], [1, 0, 3], [0, -1, 2],
                    [0, 1, 2] if transverse else [0, -1, 4]]
    else:
        vertices = [[0, 0, 3], [1, 0, 2], [0 if transverse else 1, 1, 2],
                    [-1, -1, 2] if transverse else [1, -1, 2]]
    vertices = np.float32(vertices)
    direction = np.float32([.5, .25, 1.])
    vertices[:, :2] += vertices[:, 2, None] * direction[:2]
    faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]])
    if reverse:
        faces = faces[:, ::-1]
    primitive = Triangles3()
    index = bvh.build(primitive, primitive.indexed(vertices, faces),
                      config=bvh.Config(leaf_size_threshold=1))
    _assert_oblique_parity(index, direction, transverse, 4)


@_CUDA_REQUIRED
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("transverse", [False, True], ids=["tangent", "transverse"])
def test_oblique_closed_polygon_parity(reverse, transverse):
    vertices = np.float32([[0, 3], [1, 2], [-1 if transverse else 1, 1]])
    direction = np.float32([.5, 1.])
    vertices[:, 0] += .5 * vertices[:, 1]
    if reverse:
        vertices = vertices[::-1]
    primitive = Segments2()
    data = primitive.data(vertices, np.roll(vertices, -1, axis=0))
    index = bvh.build(primitive, data, config=bvh.Config(leaf_size_threshold=1))
    _assert_oblique_parity(index, direction, transverse, 3)


def _assert_oblique_parity(index, direction, transverse, max_hits):
    for mode in _RAY_MODES:
        query = bind(index.spec, mode)
        args = {"max_hits": max_hits} if mode == "all" else {}
        # The forward ray and reversed ray on a signed interval both
        # isolate the same shared feature.
        for sign in (1, -1) if mode in ("count", "all") else (1,):
            t = np.float32(sign * 3)
            result = query(index.data, np.zeros_like(direction), sign * direction,
                           t, min_t=t, **args)
            if mode in ("first", "any"):
                np.testing.assert_array_equal(result[-1], 1)
            else:
                count = int(np.asarray(result[2] if mode == "all" else result[0]))
                assert count >= 0
                assert count % 2 == transverse
                if mode == "all":
                    np.testing.assert_array_equal(np.asarray(result[0])[:count], t)


def _assert_triangle_owners(vertices, faces, origin, direction, interval, time, owners, signed_change,
                            arithmetic=FP32):
    primitive = Triangles3()
    index = bvh.build(primitive, primitive.indexed(vertices, faces),
                      config=bvh.Config(leaf_size_threshold=1))
    origin, direction = np.float32(origin), np.float32(direction)
    lower, upper = interval
    for mode in _RAY_MODES:
        args = {"max_hits": len(owners)} if mode == "all" else {}
        result = bind(index.spec, mode, arithmetic=arithmetic)(
            index.data, origin, direction, upper, min_t=lower, **args,
        )
        np.testing.assert_array_equal(result[-1], 1)
        if mode == "first":
            np.testing.assert_array_equal(result[0], time)
            np.testing.assert_array_equal(result[2], 1)
        elif mode == "any":
            np.testing.assert_array_equal(result[0], 1)
        elif mode == "count":
            np.testing.assert_array_equal(result[0], len(owners))
            assert int(result[0]) % 2 == signed_change % 2
        else:
            times, ids, count, _ = result
            np.testing.assert_array_equal(count, len(owners))
            np.testing.assert_array_equal(times, time)
            ids = np.asarray(ids)
            np.testing.assert_array_equal(np.sort(ids), owners)
            a, b, c = vertices[faces[ids]].astype(np.float64).transpose(1, 0, 2)
            facing = np.cross(b - a, c - a) @ direction
            assert np.count_nonzero(facing < 0) - np.count_nonzero(facing > 0) == signed_change


@_CUDA_REQUIRED
@pytest.mark.parametrize("reverse", [False, True])
def test_folded_triangle_vertex_has_three_owners(reverse):
    vertices = np.float32([
        [0, 0, 0], [0, 0, -4],
        [1, 0, 1], [1, 1, 1], [-1, 1, -1], [-1, 0, -1],
        [-1, -1, 1], [0, -1, -1], [1, -1, 1],
    ])
    ring = np.arange(2, len(vertices))
    successors = np.roll(ring, -1)
    faces = np.array(
        [(0, a, b) for a, b in zip(ring, successors, strict=True)]
        + [(1, b, a) for a, b in zip(ring, successors, strict=True)]
    )
    if reverse:
        faces = faces[:, ::-1]
    # The upper surface has height x near the apex along the ray.
    # The ray enters the mesh once, with two front owners and one back
    # owner in the outward winding.
    _assert_triangle_owners(
        vertices, faces, [-1, 0, 0], [1, 0, 0], (.75, 1.25), 1., [3, 4, 5],
        -1 if reverse else 1,
    )


@_CUDA_REQUIRED
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_folded_tetrahedron_edge_has_two_cancelling_owners(reverse, sign):
    vertices = np.float32([[-1, 0, 3], [1, 0, 3], [0, -1, 2], [0, -1, 4]])
    faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]])
    if reverse:
        faces = faces[:, ::-1]
    # The ray touches the edge at t=3 and stays outside on both sides.
    _assert_triangle_owners(
        vertices, faces, [0, 0, 3 - 3 * sign], [0, 0, sign], (3., 3.), 3., [0, 1], 0,
    )


def _compare_with_flat_query(index, flat, origin, direction, minimum, maximum, max_hits):
    for mode in _RAY_MODES:
        query = bind(index.spec, mode)
        args = {"max_hits": max_hits} if mode == "all" else {}
        actual = query(index.data, origin, direction, maximum, min_t=minimum, **args)
        expected = query(flat.data, origin, direction, maximum, min_t=minimum, **args)
        if mode == "all":
            for output in (actual, expected):
                assert np.all(np.asarray(output[-1]) >= 0)
            for field in (0, 1):
                np.testing.assert_array_equal(
                    np.take_along_axis(actual[field], np.argsort(actual[1], axis=-1), axis=-1),
                    np.take_along_axis(expected[field], np.argsort(expected[1], axis=-1), axis=-1),
                )
            actual, expected = actual[2:], expected[2:]
        elif mode == "first":
            # The traversal can choose either ID for equal times.
            actual, expected = (*actual[:1], *actual[2:]), (*expected[:1], *expected[2:])
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, want)


def _ray_test_indexes(primitive, data, builder, count):
    # A single leaf visits all slots in the same public GPU query.
    flat = bvh.build(primitive, data, config=bvh.Config(leaf_size_threshold=count))
    np.testing.assert_array_equal(flat.data.tree.node_leaf_count, [count])
    index = bvh.build(primitive, data, builder=builder, config=bvh.Config(leaf_size_threshold=1))
    assert len(index.data.tree.node_leaf_count) > 1
    return index, flat


def _segment_slot_hits(primitive, a, b, origins, directions, minimum, maximum):
    """Evaluate every slot, skipping tree traversal and keeping the primitive clamp."""
    Data = primitive.data_type
    prepare = primitive.space.prepare_ray
    intersect = primitive.ray.specialize(FP32).intersect

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(data: Data, origins: wp.array(dtype=wp.vec2), directions: wp.array(dtype=wp.vec2),
                 minimum: wp.array(dtype=float), maximum: wp.array(dtype=float),
                 hits: wp.array3d(dtype=wp.vec2)):
        half_open, row, slot = wp.tid()
        frame = wp.static(prepare)(origins[row], directions[row])
        hits[half_open, row, slot] = wp.static(intersect)(
            frame, minimum[row], maximum[row], data, slot, half_open != 0, True,
        )

    configure_query_kernel(evaluate, bind(bvh.IndexSpec(primitive), "first"))
    with wp.ScopedDevice("cuda:0"):
        geometry = Data()
        geometry.a = wp.array(a, dtype=wp.vec2)
        geometry.b = wp.array(b, dtype=wp.vec2)
        bounds = [wp.array(np.broadcast_to(x, (len(origins),)), dtype=wp.float32)
                  for x in (minimum, maximum)]
        inputs = [geometry, wp.array(origins, dtype=wp.vec2), wp.array(directions, dtype=wp.vec2),
                  *bounds]
        shape = (2, len(origins), len(a))
        output = wp.empty(shape, dtype=wp.vec2)
        wp.launch(evaluate, shape, inputs=inputs, outputs=[output])
        observed = output.numpy()
    assert np.all(observed[..., 1] >= 0)
    return observed[..., 0], observed[..., 1] == 1


def _assert_segment_queries_match_slots(index, origins, directions, minimum, maximum, times, hits):
    for mode in _RAY_MODES:
        ownership = int(mode in ("count", "all"))
        eligible, slot_times = hits[ownership], times[ownership]
        count = eligible.sum(axis=-1)
        args = {"max_hits": eligible.shape[-1]} if mode == "all" else {}
        result = tuple(map(np.asarray, bind(index.spec, mode)(
            index.data, origins, directions, maximum, min_t=minimum, **args,
        )))
        np.testing.assert_array_equal(result[-1], count > 0)
        if mode in ("first", "any"):
            np.testing.assert_array_equal(result[-2], count > 0)
        else:
            np.testing.assert_array_equal(result[-2], count)
        if mode == "first":
            rows = np.flatnonzero(count)
            ids = result[1][rows]
            assert np.all(ids >= 0)
            assert np.all(eligible[rows, ids])
            nearest = np.where(eligible, slot_times, np.inf).min(axis=-1)
            np.testing.assert_array_equal(result[0][rows], nearest[rows])
            np.testing.assert_array_equal(result[0][rows], slot_times[rows, ids])
        elif mode == "all":
            for row, size in enumerate(count):
                ids = result[1][row, :size]
                order = np.argsort(ids)
                np.testing.assert_array_equal(ids[order], np.flatnonzero(eligible[row]))
                np.testing.assert_array_equal(result[0][row, :size][order],
                                              slot_times[row, eligible[row]])


@_CUDA_REQUIRED
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_near_parallel_segment_endpoints_match_brute_force(builder, reverse, transpose):
    # A compact slice of the old endpoint sweep. The far side differs
    # from the ray by 1/n, below the rounding uncertainty from translation
    # and shear. Some events move far from the exact endpoint time.
    n = 2**22
    direction = np.float32([n, n-1])
    offsets = np.float32([[0, 0], [0, -4], [0, -8], [0, -12]])
    near = np.ldexp(np.float32([3, 5, 3, 7])[:, None] * direction,
                    np.array([-24, -14, -32, -40])[:, None])
    far = np.broadcast_to(np.float32([n+1, n]), near.shape)
    a, b = near + offsets, far + offsets
    origins = offsets - direction
    if transpose:
        a, b, origins, direction = a[:, ::-1], b[:, ::-1], origins[:, ::-1], direction[::-1]
    if reverse:
        a, b = b, a
    directions = np.broadcast_to(direction, origins.shape)
    primitive = Segments2()
    # Give SAH a profitable split even when the grazing segments overlap
    # almost completely.
    a_with_decoy = np.vstack([a, np.float32([16*n, 24*n])])
    b_with_decoy = np.vstack([b, np.float32([16*n+1, 24*n])])
    count = len(a_with_decoy)
    data = primitive.data(a_with_decoy, b_with_decoy)
    index, flat = _ray_test_indexes(primitive, data, builder, count)
    times, hits = _segment_slot_hits(
        primitive, a_with_decoy, b_with_decoy, origins, directions, 0., 3.,
    )
    assert np.any(hits, axis=(1, 2)).all()
    for tree in (index, flat):
        _assert_segment_queries_match_slots(tree, origins, directions, 0., 3., times, hits)

    ownership, rows, slots = np.nonzero(hits)
    ray_endpoints = (
        (np.stack([a_with_decoy, b_with_decoy], axis=1)[slots].astype(np.float64)
         - origins[rows, None, :]) / directions[rows, None, :]
    )
    slab_enter = ray_endpoints.min(axis=1).max(axis=-1)
    slab_leave = ray_endpoints.max(axis=1).min(axis=-1)
    caps = times[ownership, rows, slots]
    assert np.all(caps >= slab_enter * (1 - 2.**-20))
    assert np.all(caps <= slab_leave * (1 + 2.**-20))
    replay_times, replay_hits = _segment_slot_hits(
        primitive, a_with_decoy, b_with_decoy, origins[rows], directions[rows], caps, caps,
    )
    assert np.all(replay_hits[ownership, np.arange(len(caps)), slots])
    for tree in (index, flat):
        _assert_segment_queries_match_slots(
            tree, origins[rows], directions[rows], caps, caps, replay_times, replay_hits,
        )


@_CUDA_REQUIRED
@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_first_ray_box_large_direction_admits_point_caps(builder):
    # Exercise a large direction with a normal reciprocal. Keep the
    # projected area small enough for the time quotient to stay in range.
    direction = np.float32([2.**125, 2.**124, 0])
    x = np.float32([1e5, 1.01e5, 1.02e5])
    triangles = np.float32([
        [[z, .5*z-.0625, -.5], [z, .5*z+.0625, -.5], [z, .5*z, 1.]]
        for z in x
    ])
    primitive = Triangles3()
    count = len(x)
    data = primitive.indexed(triangles.reshape(-1, 3), np.arange(3*count).reshape(-1, 3))
    index, flat = _ray_test_indexes(primitive, data, builder, count)
    origin = np.zeros(3, np.float32)
    result = bind(flat.spec, "all")(flat.data, origin, direction, max_hits=count)
    times, ids, actual_count, status = map(np.asarray, result)
    assert actual_count == count and status == 1
    np.testing.assert_allclose(times, x[ids] / direction[0], rtol=2.**-20, atol=0.)
    _compare_with_flat_query(index, flat, np.broadcast_to(origin, (count, 3)),
                             np.broadcast_to(direction, (count, 3)), times, times, count)


@pytest.mark.parametrize("shape", ["segment", "triangle", "quad"])
def test_cfp32_crossing_resolves_unrounded_shear(shape):
    if shape == "segment":
        primitive = Segments2()
        inside = [[3, 0], [3, 1]]
        outside = [[3, 1e-8], [3, 1]]
        origins = [[0, -2.**-26], [0, -1]]
        direction = [3, 1]
    elif shape == "triangle":
        primitive = Triangles3()
        inside = [[3, 0, -1], [3, 1, -1], [3, 1, 1]]
        outside = [[3, 1e-8, -1], [3, 1, -1], [3, 1e-8, 1]]
        origins = [[0, -2.**-26, 0], [0, -1, 0]]
        direction = [3, 1, 0]
    else:
        primitive = PlanarQuads3()
        inside = [[3, 0, -1], [3, 1, -1], [3, 1, 1], [3, 0, 1]]
        outside = [[3, 1e-8, -1], [3, 1, -1], [3, 1, 1], [3, 1e-8, 1]]
        origins = [[0, -2.**-26, 0], [0, -1, 0]]
        direction = [3, 1, 0]

    for vertices, origin, hit in zip((inside, outside), origins, (True, False), strict=True):
        index = bvh.build(primitive, primitive.indexed(vertices, [list(range(len(vertices)))]))
        for mode in ("first", "any", "count", "all"):
            options = {"max_hits": 1} if mode == "all" else {}
            result = bind(index.spec, mode, arithmetic=CFP32)(
                index.data, np.float32(origin), np.float32(direction), 2., **options
            )
            assert int(result[-1]) == hit
            if mode in ("first", "all") and hit:
                np.testing.assert_array_equal(result[0], 1.)


def test_cfp32_triangle_grazing_crossing_time():
    primitive = Triangles3()
    vertices = [[-1, -1, -2.**-10], [-1, 1, -2.**-10], [1, 0, 6 + 2.**-10]]
    index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
    time, _, hit, status = bind(index.spec, "first", arithmetic=CFP32)(
        index.data, np.float32([-1, 0, 0]), np.float32([1, 0, 3]), 2.
    )
    assert bool(hit) and int(status) == 1
    assert float(time) == 1.
