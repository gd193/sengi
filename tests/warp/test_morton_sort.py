"""Morton encoders and Warp/JAX stable permutations."""
from fractions import Fraction
from functools import partial

import jax
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi.geometry.space import Space2, Space3  # noqa: E402
from sengi.warp import sort  # noqa: E402


@pytest.fixture
def device():
    if not wp.is_cuda_available():
        pytest.skip("requires a CUDA GPU")
    return wp.get_device("cuda:0")


@pytest.fixture(params=[Space2(), Space3()], ids=["2d", "3d"])
def space(request):
    return request.param


def _interleave(coordinates, axis_bits):
    dimension = coordinates.shape[1]
    key = np.zeros(len(coordinates), dtype=np.uint64)
    for bit in range(axis_bits):
        for axis in range(dimension):
            component = (coordinates[:, axis] >> np.uint64(bit)) & np.uint64(1)
            key |= component << np.uint64(dimension * bit + axis)
    return key


def _unpack(keys, dimension, axis_bits):
    coordinates = np.zeros((len(keys), dimension), dtype=np.int64)
    for bit in range(axis_bits):
        for axis in range(dimension):
            component = (keys >> np.uint64(dimension * bit + axis)) & np.uint64(1)
            coordinates[:, axis] |= component.astype(np.int64) << bit
    return coordinates


def _points(space, values, device):
    return wp.array(values, dtype=space.point_type, device=device)


def _exact_cells(points, lower, upper, axis_bits):
    cells = 1 << axis_bits
    bounds = [(Fraction(float(lo)), Fraction(float(hi))) for lo, hi in zip(lower, upper, strict=True)]
    return np.array([
        [min(cells - 1, max(0, (Fraction(float(p)) - lo) * cells // (hi - lo)))
         if lo != hi else 0 for p, (lo, hi) in zip(point, bounds, strict=True)]
        for point in points
    ], dtype=np.int64)


def test_exact_interleaving(space, device):
    dim = space.dimension
    axis_bits = space.morton_bits // dim
    cells = 1 << axis_bits
    coordinates = np.concatenate([
        np.zeros((1, dim), np.uint64),
        np.full((1, dim), cells - 1, np.uint64),
        (np.eye(dim, dtype=np.uint64) *
         (np.uint64(1) << np.arange(axis_bits, dtype=np.uint64))[:, None, None]).reshape(-1, dim),
    ])
    lower = _points(space, np.zeros((1, dim), np.float32), device)
    upper = _points(space, np.full((1, dim), cells, np.float32), device)
    points = np.vstack((coordinates.astype(np.float32), np.full((1, dim), -1.0, np.float32),
                        np.full((1, dim), cells, np.float32)))
    keys = sort.morton_keys_device(space, _points(space, points, device), lower, upper).numpy()
    np.testing.assert_array_equal(keys[:-2], _interleave(coordinates, axis_bits))
    assert keys[1] == (1 << space.morton_bits) - 1
    np.testing.assert_array_equal(keys[-2:], keys[:2])


@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"])
def test_quantization_and_box_reduction(space, device_name):
    if device_name == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("requires a CUDA GPU")
    device = wp.get_device(device_name)
    dim = space.dimension
    axis_bits = space.morton_bits // dim
    points = np.random.default_rng(42).uniform(-4, 9, size=(1003, dim)).astype(np.float32)
    points[:, 0] = 2.0
    lower, upper = points.min(axis=0), points.max(axis=0)
    resident = _points(space, points, device)
    actual_lower, actual_upper = sort.point_bounds_device(space, resident)
    np.testing.assert_array_equal(actual_lower.numpy(), lower[None])
    np.testing.assert_array_equal(actual_upper.numpy(), upper[None])
    keys = sort.morton_keys_device(space, resident).numpy()
    expected = _exact_cells(points, lower, upper, axis_bits)
    max_error = 4 if dim == 2 else 1
    np.testing.assert_array_less(np.abs(_unpack(keys, dim, axis_bits) - expected), max_error + 1)


@pytest.mark.parametrize("space,max_error", [(Space2(), 4), (Space3(), 1)], ids=["2d", "3d"])
def test_quantization_rounding_compounds_near_box_edge(space, max_error, device):
    dim = space.dimension
    axis_bits = space.morton_bits // dim
    lower = np.zeros(dim, np.float32)
    upper = np.zeros(dim, np.float32)
    points = np.zeros((1, dim), np.float32)
    lower[0], upper[0], points[0, 0] = -1.2819981575012207, 11.688650131225586, 11.6533784866333
    keys = sort.morton_keys_device(space, _points(space, points, device),
                                   _points(space, lower[None], device),
                                   _points(space, upper[None], device)).numpy()
    expected = _exact_cells(points, lower, upper, axis_bits)
    np.testing.assert_array_less(np.abs(_unpack(keys, dim, axis_bits) - expected), max_error + 1)


def test_scale_rounding_near_top_2d_cells(device):
    space = Space2()
    axis_bits = space.morton_bits // space.dimension
    lower = np.zeros((1, 2), np.float32)
    upper = np.array([[8.471026907427538e-26, 2.4772251094873354e-07]], np.float32)
    points = np.array([[8.345263990207842e-26, 2.4361003170270124e-07]], np.float32)
    keys = sort.morton_keys_device(space, _points(space, points, device), _points(space, lower, device),
                                   _points(space, upper, device)).numpy()
    expected = _exact_cells(points, lower[0], upper[0], axis_bits)
    np.testing.assert_array_less(np.abs(_unpack(keys, 2, axis_bits) - expected), 5)


def test_quantization_with_large_normal_span(space, device):
    dim = space.dimension
    axis_bits = space.morton_bits // dim
    lower = np.zeros((1, dim), np.float32)
    upper = np.full((1, dim), 2.**127, np.float32)
    points = upper * np.float32(0.5)
    keys = sort.morton_keys_device(space, _points(space, points, device), _points(space, lower, device),
                                   _points(space, upper, device)).numpy()
    expected = _exact_cells(points, lower[0], upper[0], axis_bits)
    max_error = 4 if dim == 2 else 1
    np.testing.assert_array_less(np.abs(_unpack(keys, dim, axis_bits) - expected), max_error + 1)


@pytest.mark.parametrize("begin_bit,end_bit", [(0, 48), (0, 63), (2, 5), (8, 8), (0, 64)])
def test_stable_bit_range(begin_bit, end_bit, device):
    values = np.array([3, 5, 5, 1, 21, 21, 2**63 + 5, 2**60 + 1, 0, 2**48 + 1],
                      dtype=np.uint64)
    keys = wp.array(values, dtype=wp.uint64, device=device)
    mask = np.uint64((1 << (end_bit - begin_bit)) - 1)
    expected = np.argsort((values >> np.uint64(begin_bit)) & mask, kind="stable")
    order = sort.sort_permutation_device(keys, begin_bit=begin_bit, end_bit=end_bit).numpy()
    np.testing.assert_array_equal(order, expected)
    assert order.dtype == np.int32
    np.testing.assert_array_equal(keys.numpy(), values)


@pytest.mark.parametrize("count", [0, 1, 259])
@pytest.mark.parametrize("device_name,platform", [("cpu", "cpu"), ("cuda:0", "gpu")])
def test_jit_matches_device(space, count, device_name, platform):
    if device_name == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("requires a CUDA GPU")
    device = wp.get_device(device_name)
    points = np.random.default_rng(50).integers(-4, 9, size=(count, space.dimension)).astype(np.float32)
    resident = _points(space, points, device)
    lower, upper = sort.point_bounds_device(space, resident)
    raw_keys = sort.morton_keys_device(space, resident)
    order = sort.sort_permutation_device(raw_keys, end_bit=space.morton_bits)
    fused = sort.morton_order_device(space, resident)
    assert fused.device == device and fused.dtype == wp.int32
    np.testing.assert_array_equal(fused.numpy(), order.numpy())
    with jax.enable_x64(), jax.default_device(platform):
        jax_points = jax.numpy.asarray(points)

        @jax.jit
        def all_entries(coords):
            lo, hi = sort.point_bounds(space, coords)
            keys = sort.morton_keys(space, coords)
            boxed = sort.morton_keys(space, coords, lo, hi)
            return lo, hi, keys, boxed, sort.sort_permutation(keys, end_bit=space.morton_bits)

        lo, hi, keys, boxed, permutation = all_entries(jax_points)
        np.testing.assert_array_equal(jax.jit(partial(sort.morton_order, space))(jax_points).indices,
                                      fused.numpy())
        np.testing.assert_array_equal(lo, lower.numpy()[0])
        np.testing.assert_array_equal(hi, upper.numpy()[0])
        np.testing.assert_array_equal(keys, raw_keys.numpy())
        np.testing.assert_array_equal(boxed, keys)
        np.testing.assert_array_equal(permutation, order.numpy())
        np.testing.assert_array_equal(permutation,
                                      jax.jit(partial(sort.sort_permutation, end_bit=space.morton_bits))(keys))


def test_morton_order_in_cuda_command_buffer(space, device):
    # Exercise XLA command-buffer replay even for this small composition.
    @partial(jax.jit, compiler_options={"xla_gpu_graph_min_graph_size": 1})
    def ordered(points):
        lower, upper = sort.point_bounds(space, points)
        boxed = sort.morton_keys(space, points, lower, upper)
        keys = sort.morton_keys(space, points)
        order = sort.sort_permutation(keys, begin_bit=4, end_bit=16)
        return keys, boxed, points[order], order

    rng = np.random.default_rng(42)
    with jax.enable_x64(), jax.default_device(wp.device_to_jax(device)):
        for _ in range(4):
            points = rng.random((131072, space.dimension), dtype=np.float32)
            keys, boxed, gathered, indices = ordered(points)
            expected = np.argsort((np.asarray(keys) >> 4) & 0xfff, kind="stable")
            np.testing.assert_array_equal(keys, boxed)
            np.testing.assert_array_equal(indices, expected)
            np.testing.assert_array_equal(gathered, points[expected])


def test_sort_uses_nondefault_cuda_device(device):
    if wp.get_cuda_device_count() < 2:
        pytest.skip("requires two visible CUDA GPUs")
    other = wp.get_device("cuda:1")
    space = Space2()
    points = np.array([[2, 0], [0, 0], [1, 0], [0, 0]], dtype=np.float32)
    with wp.ScopedDevice(device), jax.default_device("gpu"), jax.enable_x64():
        warp_keys = sort.morton_keys_device(space, _points(space, points, other))
        order = sort.sort_permutation_device(warp_keys, end_bit=space.morton_bits)
        assert order.device == other
        np.testing.assert_array_equal(order.numpy(), [1, 3, 2, 0])

        jax_device = wp.device_to_jax(other)
        jax_points = jax.device_put(points, jax_device)
        jax_keys = jax.jit(partial(sort.morton_keys, space))(jax_points)
        jax_order = jax.jit(partial(sort.sort_permutation, end_bit=space.morton_bits))(jax_keys)
        assert jax_order.device == jax_device
        np.testing.assert_array_equal(jax_keys, warp_keys.numpy())
        np.testing.assert_array_equal(jax_order, order.numpy())


def test_sort_rejects_count_before_allocation_or_dispatch(monkeypatch):
    count = 2**30
    # Only the shape is used. Backing storage is deliberately one element.
    storage = np.empty(1, dtype=np.uint64)
    warp_keys = wp.array(ptr=storage.ctypes.data, shape=(count,), dtype=wp.uint64, device="cpu")
    points = wp.array(ptr=storage.ctypes.data, shape=(count,), dtype=wp.vec2, device="cpu")
    jax_keys = jax.ShapeDtypeStruct((count,), np.uint64)

    def unexpected_call(*args, **kwargs):
        pytest.fail("oversized sort reached allocation or JAX dispatch")

    monkeypatch.setattr(wp, "empty", unexpected_call)
    monkeypatch.setattr(wp, "jax_callable", unexpected_call)
    with pytest.raises(ValueError, match="at most 1073741823 keys"):
        sort.sort_permutation_device(warp_keys)
    with pytest.raises(ValueError, match="at most 1073741823 keys"):
        sort.morton_order_device(Space2(), points)
    with jax.enable_x64(), pytest.raises(ValueError, match="at most 1073741823 keys"):
        jax.eval_shape(sort.sort_permutation, jax_keys)


def test_invalid_arguments(space, device):
    keys = wp.empty(0, dtype=wp.uint64, device=device)
    with pytest.raises(ValueError, match="bit bounds"):
        sort.sort_permutation_device(keys, begin_bit=4, end_bit=3)
    with pytest.raises(ValueError, match="bit bounds"):
        sort.sort_permutation_device(keys, end_bit=65)
    points = wp.empty(0, dtype=space.point_type, device=device)
    with pytest.raises(ValueError, match="both lower and upper"):
        sort.morton_keys_device(space, points, lower=points)


def test_morton_order_stable_flattened_and_vmapped(space):
    points = np.zeros((2, 3, space.dimension), np.float32)
    points[..., 0] = [[3, 1, 1], [2, 5, 0]]
    make_order = partial(sort.morton_order, space)
    with jax.enable_x64(False):
        order = jax.jit(make_order)(points)
        assert order.batch_shape == (2, 3)
        assert order.indices.dtype == np.int32
        np.testing.assert_array_equal(order.indices, [5, 1, 2, 3, 0, 4])
        local = jax.jit(jax.vmap(make_order))(points)
        np.testing.assert_array_equal(local.indices, [[1, 2, 0], [2, 0, 1]])
        assert make_order(points[:0]).indices.shape == (0,)
        assert make_order(points[0, 0]).batch_shape == ()
    with pytest.raises(ValueError, match="expected query shape"):
        make_order(points[..., :1])
    with pytest.raises(ValueError, match="at most"):
        jax.eval_shape(make_order, jax.ShapeDtypeStruct((2**20, 2**10, space.dimension), np.float32))
