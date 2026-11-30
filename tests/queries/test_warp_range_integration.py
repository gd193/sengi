"""Independent radius references and executable static reference typing."""
from sengi import bvh
import itertools
import jax
import numpy as np
import pytest
import warp as wp
from sengi.bvh.device_tree import DeviceTree
from sengi.metrics.nearest import Euclidean
from sengi.primitives.points import Points2, Points3
from sengi.queries.radius import bind as bind_radius
from sengi.bvh import Config
from sengi.warp.device import configure_query_kernel
from tests.support._warp_device import device_payload, run_kernel
from tests.typing.warp_api.range_valid import Context, SumState, reduction, traversal


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("cached,packed,grouped", list(itertools.product([False, True], repeat=3)))
def test_counts_against_brute_force_and_vmap(dimension, cached, packed, grouped):
    rng = np.random.default_rng(137)
    points = rng.uniform(-1, 1, (67, dimension)).astype(np.float32)
    queries = rng.uniform(-1.5, 1.5, (2, 17, dimension)).astype(np.float32)
    radii = np.linspace(0.0, 1.7, 34, dtype=np.float32).reshape(2, 17)
    primitive = (Points2() if dimension == 2 else Points3())
    index = bvh.build(primitive, primitive.data(points), config=Config(leaf_size_threshold=3))
    query = bind_radius(index.spec, Euclidean(), mode="count", cache_bounds=cached,
                        packed_nodes=packed, group_leaves=grouped)
    distance_squared = np.sum((queries.astype(np.float64)[..., None, :] - points.astype(np.float64))**2, axis=-1)
    expected = np.sum(distance_squared <= radii.astype(np.float64)[..., None]**2, axis=-1)
    counts, statuses = jax.jit(jax.vmap(lambda q, r: query(index.data, q, r)))(queries, radii)
    np.testing.assert_array_equal(counts, expected)
    np.testing.assert_array_equal(statuses, expected > 0)
    lowered = jax.jit(lambda q, r: query(index.data, q, r)).lower(queries[0], radii[0])
    assert str(lowered.compiler_ir()).count("stablehlo.custom_call") == 1


def test_typed_reference_callbacks_compile_and_mutate_caller_state():
    primitive = Points3()
    tree, geometry = bvh.build(primitive, primitive.data([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])).data
    Geometry = primitive.data_type
    reduce_fn, walk_fn = reduction.device, traversal.device

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(tree: DeviceTree, geometry: Geometry, output: wp.array(dtype=wp.float32)):
        total, status = wp.static(reduce_fn)(wp.vec3(0.0), 1.0, tree, geometry)
        state = SumState()
        state.limit = wp.inf
        ctx = Context()
        wp.static(walk_fn)(tree, ctx, state)
        output[0] = total
        output[1] = state.total
        output[2] = float(status)

    device = wp.device_from_jax(jax.devices()[0])
    (output,) = run_kernel(
        kernel, 1, [device_payload(DeviceTree, tree, device),
                    device_payload(Geometry, geometry, device)],
        [((3,), wp.float32)], queries=(reduction, traversal), device=device,
    )
    np.testing.assert_array_equal(output, [1.0, 3.0, 1.0])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_configure_kernel_with_standalone_traversal(device):
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device required")

    primitive = Points3()
    points = primitive.data([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    tree, _ = bvh.build(primitive, points, config=Config(leaf_size_threshold=1)).data
    walk = traversal.device

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(tree: DeviceTree, output: wp.array(dtype=wp.float32)):
        state = SumState()
        state.limit = wp.inf
        wp.static(walk)(tree, Context(), state)
        output[0] = state.total
        output[1] = float(state.failed)

    configure_query_kernel(kernel, traversal)
    output = wp.empty(2, dtype=wp.float32, device=device)
    wp.launch(kernel, 1, inputs=[device_payload(DeviceTree, tree, device)],
              outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy(), [3.0, 0.0])
