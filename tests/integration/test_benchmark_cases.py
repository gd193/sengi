import json

import numpy as np
import pytest
import warp as wp

from benchmarks.assets import Geometry
from benchmarks.cases import Case
from benchmarks.queries.validation import validate


def triangle():
    return Geometry(
        "fixture",
        "tiny",
        "triangles",
        {
            "vertices": np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
            ),
            "faces": np.array([[0, 1, 2]], dtype=np.int32),
        },
    )


def test_region_count_requires_a_paired_result():
    case = Case("region_count", "fixture", "tiny", batch_size=2)
    inputs = {
        "lower": np.array([[0.75, 0.75, -0.1], [1.0, 0.0, 0.0]], dtype=np.float32),
        "upper": np.array([[1.0, 1.0, 0.1], [1.0, 0.0, 0.0]], dtype=np.float32),
    }
    actual = {"value": np.array([0, 1]), "status": np.array([1, 1])}
    assert validate(case, triangle(), inputs, actual)[0] == "unchecked"
    other = dict(actual, value=np.array([1, 1]))
    status, details = validate(case, triangle(), inputs, actual, other)
    assert status == "mismatch"
    assert details["query_indices"] == [0]


def test_bad_records_remain_serializable():
    case = Case("robin_radius", "fixture", "tiny", batch_size=1)
    inputs = {"radii": np.array([0.5])}
    actual = {"distance": np.array([np.inf]), "status": np.array([-1])}
    status, details = validate(case, triangle(), inputs, actual)
    assert status == "mismatch"
    assert details["actual"]["distance"] == ["inf"]
    json.dumps(details, allow_nan=False)
    actual["distance"] = np.array([[0.5]])
    assert validate(case, triangle(), inputs, actual)[1]["wrong_batch_fields"] == [
        "distance"
    ]


def test_sample_support_compares_integral_and_checks_radius():
    case = Case("sample_boundary", "fixture", "tiny", batch_size=2)
    inputs = {
        "radii": np.array([0.5, 0.5]),
        "points": np.array([[0.2, 0.2, 0.1], [1.0, 1.0, 0.0]]),
    }
    actual = {
        "point": np.array([[0.2, 0.2, 0.0], [0.0, 0.0, 0.0]]),
        "normal": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
        "pdf": np.array([2.0, 0.0]),
        "id": np.array([0, -1]),
        "status": np.array([1, 0]),
    }
    expected = dict(actual, point=np.array([[0.25, 0.25, 0.0], [0.0, 0.0, 0.0]]))
    status, details = validate(case, triangle(), inputs, actual, expected)
    assert status == "unchecked"
    assert details["sampling"]["null_fraction"] == 0.5
    assert details["sampling"]["pdf_weighted_integral"] == 0.25
    assert details["area_difference"] == 0.0
    actual["point"][0, 2] = 1.0
    assert validate(case, triangle(), inputs, actual, expected)[0] == "mismatch"


@pytest.mark.skipif(not wp.is_cuda_available(), reason="independent CUDA ID checks")
def test_nearest_compares_distance_and_allows_tied_winners():
    geometry = Geometry(
        "fixture",
        "tiny",
        "points2",
        {"points": np.array([[-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])},
    )
    case = Case("closest_point", "fixture", "tiny", batch_size=1)
    inputs = {"radii": np.array([5.0]), "points": np.array([[0.0, 0.0]])}
    actual = {
        "point": np.array([[1.0, 0.0]]),
        "distance": np.array([1.0]),
        "id": np.array([1]),
        "status": np.array([1]),
    }
    expected = dict(actual, point=np.array([[-1.0, 0.0]]), id=np.array([0]))
    assert validate(case, geometry, inputs, actual, expected)[0] == "pass"
    wrong_id = dict(actual, id=np.array([2]))
    assert validate(case, geometry, inputs, wrong_id, expected)[0] == "mismatch"
    wrong = dict(
        actual, point=np.array([[2.0, 0.0]]), distance=np.array([2.0]), id=np.array([2])
    )
    assert validate(case, geometry, inputs, wrong, expected)[0] == "mismatch"


@pytest.mark.skipif(not wp.is_cuda_available(), reason="independent CUDA ID checks")
def test_projection_dispute_is_distinct_from_invalid_face():
    from benchmarks.execution import Job
    from benchmarks.runner import check_answers

    case = Case("closest_point", "fixture", "tiny", batch_size=1)
    inputs = {"points": np.array([[0.25, 0.25, 2.0]]), "radii": np.array([4.0])}
    job = Job(case, inputs, "projection")
    answer = {"point": np.array([[0.25, 0.25, 0.0]]), "distance": np.array([2.0]),
                  "id": np.array([0]), "status": np.array([1])}
    for point, field, status in (
        ([0.2501, 0.25, 0.0], "point", "mismatch"),
        ([0.25, 0.25, 4.0], "id", "failed"),
    ):
        peer = dict(answer, point=np.array([point]))
        for lhs, rhs in ((answer, peer), (peer, answer)):
            verdict, detail, _ = check_answers(job, triangle(), lhs, rhs, "warp", "sengi")
            assert verdict == status
            assert detail["mismatched_fields"] == {field: [0]}
            assert detail["dispute_sha256"]


@pytest.mark.skipif(not wp.is_cuda_available(), reason="independent CUDA ID checks")
def test_knn_triangle_order_uses_scores_before_fast_float_conversion():
    from benchmarks.execution import Job
    from benchmarks.runner import check_answers

    # Torus 82k, Gaussian seed 404, 10M queries, row 426063. Remap its
    # returned faces 76351, 76352, 76607, 76606 into a compact fixture.
    mesh = Geometry("fixture", "tiny", "triangles", {
        "vertices": np.array([
            [0.6357002, -0.29306182, 0.3],
            [0.6223321, -0.28689903, 0.29963863],
            [0.6548181, -0.28642333, 0.29963863],
            [0.64133155, -0.2805242, 0.3],
            [0.66031545, -0.27351162, 0.29963863],
            [0.6467157, -0.2678784, 0.3],
        ], np.float32),
        "faces": np.array([[0, 2, 3], [0, 3, 1], [3, 4, 5], [2, 4, 3]], np.int32),
    })
    case = Case("knn", "fixture", "tiny", batch_size=1)
    job = Job(case, {"points": np.array([[0.68075866, -0.29958114, 4.9902115]], np.float32),
                     "radii": np.array([np.inf], np.float32)}, "torus")
    answer = {"id": np.array([[0, 1, 2, 3]], np.int32),
              "distance": np.array([[4.690416, 4.690416, 4.6904154, 4.6904154]], np.float32),
              "count": np.array([4]), "status": np.array([1])}
    verdict, details, _ = check_answers(job, mesh, answer, None, "sengi", None)
    assert verdict == "unchecked"
    scores = details["knn_score_witness"][0]["scores"]
    assert scores == sorted(scores) and scores[1] < scores[2]
    for changed in (
        dict(answer, id=np.array([[2, 1, 0, 3]])),
        dict(answer, distance=answer["distance"] + np.float32(0.01)),
    ):
        assert check_answers(job, mesh, changed, None, "sengi", None)[0] == "mismatch"
    assert check_answers(job, mesh, answer, None, "cubql", "sengi")[0] == "mismatch"
    assert check_answers(
        job, mesh, answer, None, "sengi", None, arithmetic="cfp32"
    )[0] == "mismatch"

    # One invalid replay in the second chunk must retain its global row ID.
    n = 4097
    inputs = {k: np.repeat(v, n, axis=0) for k, v in job.inputs.items()}
    batch = {k: np.repeat(v, n, axis=0) for k, v in answer.items()}
    batch["distance"][-1] += np.float32(0.01)
    large = Job(Case("knn", "fixture", "tiny", batch_size=n), inputs, "torus")
    verdict, details, _ = check_answers(large, mesh, batch, None, "sengi", None)
    assert verdict == "mismatch"
    assert details["query_indices"] == [n - 1]


@pytest.mark.skipif(not wp.is_cuda_available(), reason="independent CUDA ID checks")
def test_segment_witness_uses_edge_for_repeated_endpoint():
    from benchmarks import workloads

    # Original GPU answers on the star fixture, seed 404, row 1113.
    case = Case("closest_point", "star", "1024", workload="builtin", batch_size=8192)
    geometry = workloads.builtin_geometry("star", "1024")
    inputs = {k: v[1113:1114] for k, v in workloads.make_inputs(case, geometry).items()}
    left = {"point": np.array([[0.8517728, -0.77190375]], np.float32),
            "distance": np.array([0.4470001], np.float32), "id": np.array([904]),
            "status": np.array([1])}
    right = dict(left, point=np.array([[0.85183024, -0.77205396]], np.float32),
                 id=np.array([903]))
    single = Case("closest_point", "star", "1024", workload="builtin", batch_size=1)
    assert validate(single, geometry, inputs, left, right)[0] == "pass"


@pytest.mark.skipif(not wp.is_cuda_available(), reason="independent CUDA ID checks")
def test_bunny_shared_edge_witness_avoids_rounded_distance_tie():
    # Bunny large, Gaussian seed 404, row 568. The query projects just
    # inside the edge shared by triangles 5078 and 6014.
    geometry = Geometry("fixture", "tiny", "triangles", {
        "vertices": np.array([
            [0.5850963, -0.03420277, 0.49322799],
            [0.61970305, -0.04459773, 0.4649407],
            [0.59661025, -0.0097541, 0.46772525],
            [0.61406684, -0.0020424535, 0.44160166],
        ], np.float32),
        "faces": np.array([[0, 1, 2], [1, 3, 2]], np.int32),
    })
    inputs = {"points": np.array([[2.2459307, 0.95271027, 2.1006124]], np.float32),
              "radii": np.array([4.0])}
    answer = {"point": np.array([[0.5966738, -0.009849955, 0.4677176]], np.float32),
                  "distance": np.array([2.5125515], np.float32), "id": np.array([1]), "status": np.array([1])}
    case = Case("closest_point", "fixture", "tiny", batch_size=1)
    assert validate(case, geometry, inputs, answer, dict(answer, id=np.array([0])))[0] == "pass"


def test_sample_support_flags_systematic_pdf_error():
    n = 32
    case = Case("sample_boundary", "fixture", "tiny", batch_size=n)
    positions = np.tile([0.2, 0.2, 0.0], (n, 1))
    inputs = {"radii": np.full(n, 0.5), "points": positions}
    actual = {
        "point": positions,
        "normal": np.tile([0.0, 0.0, 1.0], (n, 1)),
        "pdf": np.full(n, 2.0),
        "id": np.zeros(n, dtype=int),
        "status": np.ones(n, dtype=int),
    }
    assert validate(case, triangle(), inputs, actual, actual)[0] == "sample support"
    noisy_pdf = np.tile([1 / 3, 1.0], n // 2)
    stable = dict(actual, pdf=np.full(n, 0.5))
    noisy = dict(actual, pdf=noisy_pdf)
    status, details = validate(case, triangle(), inputs, noisy, stable)
    assert status == "unchecked" and details["area_tolerance"] > 0.2
    expected = dict(actual, pdf=np.full(n, 1.0))
    status, details = validate(case, triangle(), inputs, actual, expected)
    assert status == "mismatch"
    assert details["area_check"] == "mismatch"
    rejected = dict(actual, pdf=np.zeros(n), id=np.full(n, -1), status=np.zeros(n))
    assert validate(case, triangle(), inputs, rejected, expected)[0] == "mismatch"
    assert validate(case, triangle(), inputs, rejected, rejected)[0] == "unchecked"


def test_polygon_silhouette_accepts_distinct_native_numbering():
    from benchmarks.workloads import builtin_geometry

    geometry = builtin_geometry("segments2", 4)
    case = Case("closest_silhouette", "segments2", "4", batch_size=1)
    inputs = {"radii": np.array([2.0]), "points": np.array([[0.0, 0.0]])}
    expected = {
        "point": np.array([[1.0, 1.0]]),
        "distance": np.array([np.sqrt(2)]),
        "id": np.array([0]),
        "status": np.array([1]),
    }
    actual = dict(expected, id=np.array([15]))
    assert validate(case, geometry, inputs, actual, expected)[0] == "pass"


def test_workload_types_are_checked_before_generation():
    from benchmarks.workloads import builtin_geometry, make_inputs

    geometry = builtin_geometry("points3", 16)
    case = Case("knn", "points3", "16", workload="near_surface")
    with pytest.raises(ValueError, match="near_surface requires indexed triangles"):
        make_inputs(case, geometry)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="independent CUDA ID checks")
def test_all_hits_overflow_preserves_total_and_allows_different_stored_hits():
    vertices = triangle().arrays["vertices"]
    mesh = Geometry(
        "two-faces",
        "tiny",
        "triangles",
        {
            "vertices": np.vstack((vertices, vertices + [0, 0, 1])),
            "faces": np.arange(6).reshape(2, 3),
        },
    )
    case = Case(
        "all_hits", mesh.name, mesh.size, batch_size=1, parameters={"max_hits": 1}
    )
    inputs = {
        "origins": np.array([[0.25, 0.25, -1.0]]),
        "directions": np.array([[0.0, 0.0, 1.0]]),
        "min_t": np.array([0.0]),
        "max_t": np.array([10.0]),
    }
    first = {
        "count": np.array([2]),
        "status": np.array([-2]),
        "id": np.array([[0]]),
        "distance": np.array([[1.0]]),
    }
    last = {**first, "id": np.array([[1]]), "distance": np.array([[2.0]])}
    assert validate(case, mesh, inputs, last, first)[0] == "pass"
    from dataclasses import replace
    for total, status in ((2, 1), (3, -2)):
        pair = {"count": np.array([total]), "status": np.array([status]),
                    "id": np.array([[0, 1]]), "distance": np.array([[1., 2.]])}
        two = replace(case, parameters={"max_hits": 2})
        swapped = dict(pair, distance=np.array([[2., 1.]]))
        verdict, detail = validate(two, mesh, inputs, swapped, pair)
        assert verdict == "mismatch" and detail["mismatched_fields"]["id"] == [0]
        assert validate(two, mesh, inputs, dict(swapped, id=np.array([[1, 0]])), pair)[0] == "pass"
    assert (
        validate(case, mesh, inputs, {**last, "count": np.array([1])}, first)[0]
        == "mismatch"
    )


@pytest.mark.skipif(not wp.is_cuda_available(), reason="independent CUDA ID checks")
def test_complete_all_hits_compares_crossing_distances_and_multiplicity():
    mesh = Geometry(
        "shared-edge",
        "tiny",
        "triangles",
        {"vertices": np.eye(4, 3), "faces": np.array([[0, 1, 2], [1, 0, 3]])},
    )
    case = Case(
        "all_hits", mesh.name, mesh.size, batch_size=1, parameters={"max_hits": 2}
    )
    inputs = {"min_t": np.array([0.0]), "max_t": np.array([5.0]),
              "origins": np.array([[0.5, 0.5, -2.0]]), "directions": np.array([[0., 0., 1.]])}
    hit = {
        "count": np.array([1]),
        "status": np.array([1]),
        "id": np.array([[0, -1]]),
        "distance": np.array([[2.0, np.inf]]),
    }
    adjacent = dict(hit, id=np.array([[1, -1]]))
    assert validate(case, mesh, inputs, adjacent, hit)[0] == "pass"
    assert (
        validate(
            case, mesh, inputs, dict(adjacent, distance=np.array([[3.0, np.inf]])), hit
        )[0]
        == "mismatch"
    )
    duplicate = dict(
        hit, count=np.array([2]), id=np.array([[0, 0]]), distance=np.array([[2.0, 2.0]])
    )
    assert validate(case, mesh, inputs, duplicate, hit)[0] == "mismatch"


def test_winner_misses_require_the_documented_distance():
    case = Case("first_hit", "fixture", "tiny", batch_size=1)
    inputs = {"min_t": np.array([0.0]), "max_t": np.array([10.0])}
    miss = {
        "hit": np.array([0]),
        "status": np.array([0]),
        "id": np.array([-1]),
        "distance": inputs["max_t"],
    }
    assert validate(case, triangle(), inputs, miss)[0] == "unchecked"
    for bad in (0.0, np.nan, np.inf):
        assert (
            validate(case, triangle(), inputs, dict(miss, distance=np.array([bad])))[0]
            == "mismatch"
        )


def test_near_surface_radius_fixture_samples_both_sides_and_empty_space():
    from benchmarks.workloads import make_inputs

    mesh = triangle()
    case = Case(
        "radius_any", mesh.name, mesh.size, workload="near_surface", batch_size=1024
    )
    inputs = make_inputs(case, mesh)
    radii = inputs["radii"]
    offsets = inputs["points"][:, 2]
    assert np.all(radii == np.float32(0.05))
    assert np.any(offsets < -radii) and np.any(offsets > radii)
    assert np.any(np.abs(offsets) < radii / 2)
    assert np.all(np.abs(offsets) <= 2 * radii)


@pytest.mark.parametrize("primitive", ["triangles", "points3", "segments2", "points2"])
def test_closest_point_leaf_scheduling(primitive):
    from benchmarks.adapters.sengi import PRIMITIVES, launch_query
    from sengi.bvh import IndexSpec
    from sengi.queries import nearest

    spec = IndexSpec(PRIMITIVES[primitive])
    case = Case("closest_point", primitive, "tiny")
    assert launch_query(case, spec) is nearest.bind(spec)
    for grouped, schedule in ((True, "grouped"), (False, "flat")):
        case = Case("closest_point", primitive, "tiny", parameters={"group_leaves": grouped})
        assert launch_query(case, spec).describe()["components"]["scheduling"] == schedule


def test_triangle_benchmark_binds_requested_arithmetic():
    from benchmarks.adapters.sengi import launch_query
    from sengi.bvh import IndexSpec
    from sengi.primitives import Triangles3

    spec = IndexSpec(Triangles3())
    for query in ("closest_point", "nearest_selected", "knn", "radius_any", "radius_count",
                  "radius_accumulate", "robin_radius"):
        case = Case(query, "sphere", "large")
        assert launch_query(case, spec).describe()["components"]["arithmetic"] == "fp32"
        assert launch_query(case, spec, arithmetic="cfp32").describe()["components"]["arithmetic"] == "cfp32"


def test_disagreement_signature_covers_rows_after_last_example():
    case = Case("count_hits", "fixture", "tiny", batch_size=20)
    first = {"value": np.ones(20, np.int32), "status": np.ones(20, np.int32)}
    second = dict(first, value=np.full(20, 2, np.int32))
    _, before = validate(case, triangle(), {}, second, first)
    second["value"][-1] = 3
    _, after = validate(case, triangle(), {}, second, first)
    assert before["failed_rows"] == after["failed_rows"] == 20
    assert before["actual"] == after["actual"]
    assert before["dispute_sha256"] != after["dispute_sha256"]


def test_mesh_draw_reuse_keeps_per_query_inputs_and_one_live_draw():
    from dataclasses import replace

    from benchmarks import planner, runner, workloads
    from benchmarks.results import array_digest

    mesh = triangle()
    base = Case("radius_count", mesh.name, mesh.size, workload="near_surface", batch_size=37)
    cases = {
        "a": base,
        "b": replace(base, seed=190),
        "c": replace(base, query="sample_boundary", order="morton"),
        "d": replace(base, parameters={"radius": 0.125}),
        "e": replace(base, query="region_any"),
        "f": replace(base, query="first_hit"),
    }
    draws = workloads.mesh_batches(mesh)
    jobs = {job.key: job for group in planner.execution_groups(cases)
            for job in runner.make_jobs(group, mesh, draws=draws)}
    assert jobs["a"].inputs["points"] is jobs["c"].inputs["points"]
    assert draws.cache_info().currsize == 1
    assert draws.cache_info().hits == 2
    for key, case in cases.items():
        assert array_digest(jobs[key].inputs) == array_digest(workloads.make_inputs(case, mesh))
