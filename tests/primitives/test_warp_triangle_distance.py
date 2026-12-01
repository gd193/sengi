"""Analytic triangle projections and their closed distance caps."""

import jax
import numpy as np
import pytest

from sengi import bvh
from sengi.primitives.triangles import Triangles3
from sengi.queries import knn, nearest, radius


REGULAR = ((0, 0, 0), (16, 0, 0), (0, 16, 0))


@pytest.mark.parametrize(
    ("vertices", "query", "foot", "distance"),
    [
        (REGULAR, (-3, -4, 0), (0, 0, 0), 5),
        (REGULAR, (19, -4, 0), (16, 0, 0), 5),
        (REGULAR, (-3, 20, 0), (0, 16, 0), 5),
        (REGULAR, (8, -5, 12), (8, 0, 0), 13),
        (REGULAR, (-5, 8, 12), (0, 8, 0), 13),
        (REGULAR, (10, 10, 1), (8, 8, 0), 3),
        (REGULAR, (4, 4, 7), (4, 4, 0), 7),
        (REGULAR, (-3 * 2**20, -4 * 2**20, 0), (0, 0, 0), 5 * 2**20),
        (((0, 0, 0), (16, 0, 0), (1, 2**-18, 0)), (1, 2**-20, 5), (1, 2**-20, 0), 5),
        (((0, 0, 0), (16, 0, 0), (8, 0, 0)), (6, -5, 12), (6, 0, 0), 13),
        (((0, 0, 0),) * 3, (-3, -4, 0), (0, 0, 0), 5),
    ],
    ids=(
        "vertex-a", "vertex-b", "vertex-c", "edge-ab", "edge-ca", "edge-bc",
        "face", "far-vertex", "skinny-face", "collapsed-edge", "collapsed-point",
    ),
)
def test_triangle_projection_and_closed_cap(vertices, query, foot, distance):
    gpu_devices = [device for device in jax.devices() if device.platform == "gpu"]
    if not gpu_devices:
        pytest.skip("GPU triangle projection test requires CUDA")
    primitive = Triangles3()
    with jax.default_device(gpu_devices[0]):
        index = bvh.build(primitive, primitive.indexed(vertices, [[0, 1, 2]]))
        queries = np.broadcast_to(np.asarray(query, np.float32), (2, 3)).copy()
        cap = np.float32(distance)
        caps = np.array([np.nextafter(cap, np.float32(0)), cap], np.float32)
        points, distances, ids, statuses = map(
            np.asarray, nearest.bind(index.spec)(index.data, queries, caps)
        )
        np.testing.assert_array_equal(points[1], foot)
        np.testing.assert_array_equal(distances, [np.inf, cap])
        np.testing.assert_array_equal(ids, [-1, 0])
        np.testing.assert_array_equal(statuses, [0, 1])

        distances, ids, counts, statuses = map(
            np.asarray, knn.bind(index.spec, 1)(index.data, queries, caps)
        )
        np.testing.assert_array_equal(distances[:, 0], [np.inf, cap])
        np.testing.assert_array_equal(ids[:, 0], [-1, 0])
        np.testing.assert_array_equal(counts, [0, 1])
        np.testing.assert_array_equal(statuses, [0, 1])

        counts, statuses = map(
            np.asarray, radius.bind(index.spec, mode="count")(index.data, queries, caps)
        )
        np.testing.assert_array_equal(counts, [0, 1])
        np.testing.assert_array_equal(statuses, [0, 1])
