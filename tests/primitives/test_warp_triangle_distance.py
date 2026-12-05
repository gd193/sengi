"""Analytic triangle projections and their closed distance caps."""

import jax
import numpy as np
import pytest
import warp as wp

from sengi import bvh
from sengi.util.precision import CFP32, FP32
from sengi.bvh.device_tree import DeviceTree
from sengi.primitives.triangles import Triangles3
from sengi.queries import knn, nearest, radius
from tests.support._warp_device import device_payload, run_kernel


REGULAR = ((0, 0, 0), (16, 0, 0), (0, 16, 0))
FAR = 2**20


@pytest.fixture(scope="module")
def gpu():
    gpu_devices = [device for device in jax.devices() if device.platform == "gpu"]
    if not gpu_devices:
        pytest.skip("GPU triangle projection test requires CUDA")
    return gpu_devices[0]


@pytest.mark.parametrize(
    ("vertices", "query", "foot", "distance"),
    [
        pytest.param(REGULAR, (-3, -4, 0), (0, 0, 0), 5, id="vertex-a"),
        pytest.param(REGULAR, (19, -4, 0), (16, 0, 0), 5, id="vertex-b"),
        pytest.param(REGULAR, (-3, 20, 0), (0, 16, 0), 5, id="vertex-c"),
        pytest.param(REGULAR, (8, -5, 12), (8, 0, 0), 13, id="edge-ab"),
        pytest.param(REGULAR, (-5, 8, 12), (0, 8, 0), 13, id="edge-ca"),
        pytest.param(REGULAR, (10, 10, 1), (8, 8, 0), 3, id="edge-bc"),
        pytest.param(REGULAR, (4, 4, 7), (4, 4, 0), 7, id="face"),
        pytest.param(REGULAR, (-3 * FAR, -4 * FAR, 0), REGULAR[0], 5 * FAR, id="far-a"),
        pytest.param(REGULAR, (16 + 3 * FAR, -4 * FAR, 0), REGULAR[1], 5 * FAR, id="far-b"),
        # The sign of the A-to-B dot controls whether the B test is reached.
        pytest.param(REGULAR, (-3 * FAR, 16 + 4 * FAR, 0), REGULAR[2], 5 * FAR, id="far-c-skip-b"),
        pytest.param(REGULAR, (3 * FAR, 16 + 4 * FAR, 0), REGULAR[2], 5 * FAR, id="far-c-after-b"),
        pytest.param(REGULAR, (8, -5 * FAR, 0), (8, 0, 0), 5 * FAR, id="far-equidistant-vertices"),
        pytest.param(REGULAR, (0, -5 * FAR, 0), REGULAR[0], 5 * FAR, id="far-zero-outgoing-dot"),
        pytest.param(
            ((0, 0, 0), (16, 0, 0), (8, 0, 0)),
            (-3 * FAR, -4 * FAR, 0), (0, 0, 0), 5 * FAR, id="far-collinear-endpoint",
        ),
        pytest.param(
            ((0, 0, 0), (0, 0, 0), (16, 0, 0)),
            (8, -5 * FAR, 0), (8, 0, 0), 5 * FAR, id="far-coincident-vertices",
        ),
        pytest.param(
            ((0, 0, 0), (16, 0, 0), (1, 2**-18, 0)),
            (1, 2**-20, FAR), (1, 2**-20, 0), FAR, id="far-skinny-face",
        ),
        *(
            pytest.param(
                ((0, 0, 0), (edge, 0, 0), (0, edge, 0)),
                (-3 * 1024 * edge, -4 * 1024 * edge, 0), (0, 0, 0), 5 * 1024 * edge,
                id=f"far-edge-scale-{exponent}",
            )
            for exponent in (-31, -30, 30, 31)
            for edge in (2.0**exponent,)
        ),
        *(
            pytest.param(
                REGULAR, (-3 * offset, -4 * offset, 0), REGULAR[0], 5 * offset,
                id=f"far-offset-scale-{exponent}",
            )
            for exponent in (60, 61)
            for offset in (2.0 ** (exponent - 2),)
        ),
        pytest.param(
            ((0, 0, 0), (16, 0, 0), (1, 2**-18, 0)),
            (1, 2**-20, 5), (1, 2**-20, 0), 5, id="skinny-face",
        ),
        pytest.param(
            ((0, 0, 0), (16, 0, 0), (8, 0, 0)),
            (6, -5, 12), (6, 0, 0), 13, id="collapsed-edge",
        ),
        pytest.param(((0, 0, 0),) * 3, (-3, -4, 0), (0, 0, 0), 5, id="collapsed-point"),
    ],
)
@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_triangle_projection_and_closed_cap(gpu, vertices, query, foot, distance, arithmetic):
    primitive = Triangles3()
    with jax.default_device(gpu):
        index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
        queries = np.broadcast_to(np.asarray(query, np.float32), (2, 3)).copy()
        cap = np.float32(distance)
        caps = np.array([np.nextafter(cap, np.float32(0)), cap], np.float32)
        points, distances, ids, statuses = map(
            np.asarray, nearest.bind(index.spec, arithmetic=arithmetic)(index.data, queries, caps)
        )
        np.testing.assert_array_equal(points[1], foot)
        np.testing.assert_array_equal(distances, [np.inf, cap])
        np.testing.assert_array_equal(ids, [-1, 0])
        np.testing.assert_array_equal(statuses, [0, 1])

        distances, ids, counts, statuses = map(
            np.asarray, knn.bind(index.spec, 1, arithmetic=arithmetic)(index.data, queries, caps)
        )
        np.testing.assert_array_equal(distances[:, 0], [np.inf, cap])
        np.testing.assert_array_equal(ids[:, 0], [-1, 0])
        np.testing.assert_array_equal(counts, [0, 1])
        np.testing.assert_array_equal(statuses, [0, 1])

        counts, statuses = map(
            np.asarray, radius.bind(index.spec, mode="count", arithmetic=arithmetic)(index.data, queries, caps)
        )
        np.testing.assert_array_equal(counts, [0, 1])
        np.testing.assert_array_equal(statuses, [0, 1])


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_far_triangle_cancellation(gpu, arithmetic):
    # The exact A-to-B dot is +3/8. Rounding P - A to float32 before
    # taking the dot gives -1/8, which would incorrectly select A.
    vertices = ((-0.5, 0, 0), (0.5, 1, 1), (-0.5, 1, 0))
    point = np.array([[2**24, -2**24, -0.125]], dtype=np.float32)
    foot = [[-0.5, 0, 0]] if arithmetic is FP32 else [[-0.375, 0.125, 0.125]]
    primitive = Triangles3()
    Geometry = primitive.data_type
    with jax.default_device(gpu):
        index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
        query = nearest.bind(index.spec, arithmetic=arithmetic)
        points, _, ids, statuses = map(np.asarray, query(index.data, point))
    np.testing.assert_array_equal(points, foot)
    np.testing.assert_array_equal(ids, [0])
    np.testing.assert_array_equal(statuses, [1])

    evaluate = query.device

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(tree: DeviceTree, geometry: Geometry, queries: wp.array[wp.vec3],
               points: wp.array[wp.vec3], statuses: wp.array[wp.int32]):
        closest, _distance, _id, status = wp.static(evaluate)(queries[0], wp.inf, tree, geometry)
        points[0] = closest
        statuses[0] = status

    device = wp.device_from_jax(gpu)
    tree, geometry = index.data
    inputs = [
        device_payload(DeviceTree, tree, device),
        device_payload(Geometry, geometry, device),
        wp.array(point, dtype=wp.vec3, device=device),
    ]
    outputs = run_kernel(kernel, 1, inputs, [(1, wp.vec3), (1, wp.int32)],
                         queries=(query,), device=device)
    np.testing.assert_array_equal(outputs[0], foot)
    np.testing.assert_array_equal(outputs[1], [1])
