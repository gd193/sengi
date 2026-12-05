"""Static nearest/kNN composition keeps query identity and one fused call."""
from sengi.util.precision import Arithmetic
from sengi import bvh
from dataclasses import dataclass, replace
from typing import Any

import jax
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi.metrics.nearest import Euclidean, NearestCallbacks, projected_euclidean, slot_evaluator
from sengi.primitives.points import Points2, Points3
from sengi.primitives.triangles.types import TriangleItem3
from sengi.primitives.triangles import Triangles3
from sengi.queries.knn import bind as bind_knn
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.radius import bind as bind_radius
from sengi.queries.candidates import PayloadCandidates, candidate_functions
from sengi.warp.contracts import make_struct


@wp.func
def candidate_score(query: Any, item: Any):
    score = query[0]
    if query[1] == -1.0:
        score = -wp.inf
    elif query[1] == 1.0:
        score = wp.inf
    elif query[1] == 2.0:
        score = wp.nan
    return item.a, score


@wp.func
def zero_bound(query: Any, lo: wp.vec3, hi: wp.vec3):
    return 0.0


@dataclass(frozen=True)
class CandidateScoreMetric:
    native: None = None

    def bind(self, primitive, arithmetic: Arithmetic):
        base = Euclidean().bind(primitive, arithmetic)
        Point = primitive.space.point_type
        Item = primitive.item_type

        @wp.func
        def evaluate_item(query: Point, item: Item, limit: float):
            return candidate_score(query, item)

        return replace(base, node_bound=zero_bound, evaluate_item=evaluate_item,
                       evaluate=slot_evaluator(Point, primitive.data_type, primitive.load, evaluate_item))


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("raw_callbacks", [True, False], ids=["raw_callbacks", "fused_metric"])
def test_candidate_score_rejection_and_failure(dimension, raw_callbacks):
    primitive = (Points2() if dimension == 2 else Points3())
    index = bvh.build(primitive, primitive.data(np.zeros((1, dimension), np.float32)))
    metric = NearestCallbacks(candidate_score, zero_bound) if raw_callbacks else CandidateScoreMetric()

    queries = np.zeros((6, dimension), np.float32)
    # Use valid query coordinates to inject nonfinite candidate scores.
    queries[0, 0], queries[-1, 0] = -1., 1.
    queries[1:4, 1] = [-1., 1., 2.]
    expected_status = [-1 if raw_callbacks else 0, -1, -1, -1, 1, 1]
    nearest = bind_nearest(index.spec, metric)(index.data, queries, 1.)
    knn = bind_knn(index.spec, 2, metric)(index.data, queries, 1.)
    radius = bind_radius(index.spec, metric, mode="count")(index.data, queries, 1.)
    for status in (nearest[-1], knn[-1], radius[-1]):
        np.testing.assert_array_equal(status, expected_status)
    np.testing.assert_array_equal(nearest[2], [-1, -1, -1, -1, 0, 0])
    np.testing.assert_array_equal(knn[2], [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(radius[0], knn[2])


def test_candidate_storage_policy_is_cached_by_shape_and_output():
    ids = candidate_functions(65)
    payload = make_struct("TestKnnPayload", {"point": wp.vec3})
    points = candidate_functions(65, payload)
    assert ids is candidate_functions(65)
    assert points is candidate_functions(65, payload)
    assert ids.storage is not points.storage
    assert not isinstance(ids, PayloadCandidates)
    assert isinstance(points, PayloadCandidates)
    assert ids.storage._fields_[0][0] == "entries"
    assert points.storage._fields_[0][0] == "payload_indices"


def test_knn_specializations_share_candidate_storage():
    spec = bvh.IndexSpec(Points2())
    flat = bind_knn(spec, 67, return_points=True, group_leaves=False)
    before = candidate_functions.cache_info()
    grouped = bind_knn(spec, 67, return_points=True, group_leaves=True)
    after = candidate_functions.cache_info()
    assert flat is not grouped
    assert after.hits == before.hits + 1
    assert after.misses == before.misses


def test_nearest_and_knn_output_policies_are_fused_and_cached():
    primitive = Points2()
    index = bvh.build(primitive, primitive.data(np.array([[1., 0.], [-1., 0.]], np.float32)))
    nearest = bind_nearest(index.spec, Euclidean())
    ids = bind_knn(index.spec, 2, Euclidean())
    points = bind_knn(index.spec, 2, Euclidean(), return_points=True)
    assert nearest.kernel is bind_nearest(index.spec, Euclidean()).kernel
    assert ids.kernel is bind_knn(index.spec, 2, Euclidean()).kernel
    assert ids.kernel is not points.kernel
    assert nearest.describe()["components"] == {
        "arithmetic": "fp32",
        "node_access": "packed", "scheduling": "grouped",
        "deferred": "cached_bound", "selection": "single", "output": "coordinates",
    }
    assert ids.describe()["components"]["selection"] == "unrolled"
    assert ids.describe()["components"]["output"] == "ids"
    assert points.describe()["components"]["output"] == "coordinates"
    assert nearest.kernel is bind_nearest(index.spec, Euclidean()).kernel

    query = np.zeros((1, 2), np.float32)
    _, distance, item_id, status = jax.jit(nearest)(index.data, query)
    scores, ids_result, count, knn_status = jax.jit(ids)(index.data, query)
    point_scores, coordinates, point_count, point_status = jax.jit(points)(index.data, query)
    np.testing.assert_array_equal(scores[0], [1., 1.])
    np.testing.assert_array_equal(ids_result[0], [0, 1])
    np.testing.assert_array_equal(coordinates[0], [[1., 0.], [-1., 0.]])
    np.testing.assert_array_equal(point_scores, scores)
    np.testing.assert_array_equal(distance, scores[:, 0])
    np.testing.assert_array_equal(item_id, ids_result[:, 0])
    np.testing.assert_array_equal([status[0], knn_status[0], point_status[0]], 1)
    np.testing.assert_array_equal([count[0], point_count[0]], 2)
    for composed in (nearest, ids, points):
        hlo = jax.jit(composed).lower(index.data, query).as_text()
        assert hlo.count("stablehlo.custom_call") == 1


def test_triangle_fused_nearest_respects_replaced_geometry_and_metric():
    primitive = Triangles3()
    metric = Euclidean()

    @wp.func
    def first_vertex(query: wp.vec3, item: TriangleItem3):
        return item.a

    @wp.func
    def weighted_vertex(query: wp.vec3, item: TriangleItem3):
        return item.a, 4.0 * wp.length_sq(query - item.a)

    raw = primitive.indexed([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], [[0, 1, 2]])
    query = np.array([.25, .25, 0.], np.float32)
    modified = Euclidean.with_ops(projected_euclidean(
        primitive.space, primitive.data_type, primitive.load, first_vertex))

    @wp.func
    def lower_bound(query: wp.vec3, lo: wp.vec3, hi: wp.vec3):
        return 0.0

    for provider, policy, point, distance in (
        (primitive, metric, query, 0.),
        (primitive, modified, [0., 0., 0.], np.linalg.norm(query)),
        (primitive, NearestCallbacks(weighted_vertex, lower_bound), [0., 0., 0.],
         4 * np.dot(query, query)),
    ):
        index = bvh.build(provider, raw)
        nearest = bind_nearest(index.spec, policy)
        actual = nearest(index.data, query)
        np.testing.assert_array_equal(actual[0], point)
        np.testing.assert_allclose(actual[1:], [distance, 0, 1])
