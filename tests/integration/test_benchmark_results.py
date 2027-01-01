"""Exercise resumable publication and the comparison gate through the benchmark CLI."""

import json
from contextlib import nullcontext

import numpy as np
import pytest
import warp as wp

from benchmarks.cli import main
from benchmarks.results import load_rows, write_report


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires a CUDA GPU")
def test_resume_replaces_missing_record_and_preserves_completed_timing(tmp_path):
    run = tmp_path / "gpu"
    args = [
        "run",
        "--mesh",
        "sphere",
        "--size",
        "small",
        "--count",
        "8",
        "--query",
        "first_hit,any_hit",
        "--adapter",
        "sengi,warp",
        "--launches",
        "1",
        "--repeats",
        "1",
        "--warmups",
        "1",
        "--output",
        str(run),
    ]
    assert main(args) == 0
    first, second, *_ = load_rows(run)
    assert first["status"] == "unchecked" and second["status"] == "pass"
    path = run / "results" / (second["id"] + ".json")
    path.unlink()
    assert list(load_rows(run))[1]["status"] == "pending"
    assert main([*args, "--resume"]) == 0
    restored = list(load_rows(run))
    assert restored[0] == first
    assert restored[1]["output_sha256"] == second["output_sha256"]

    rows = write_report([run, run], tmp_path / "comparison.csv")
    assert [row["candidate_over_baseline"] for row in rows] == [1] * 4
    candidate = tmp_path / "candidate"
    assert main([*args, "--reference-leaf-size", "8", "--output", str(candidate)]) == 0
    rows = write_report([run, candidate], tmp_path / "comparison.csv")
    assert [row["comparison"] for row in rows] == ["matched"] * 4
    record = json.loads(path.read_text())
    from benchmarks.storage import save_record
    record.pop("record_sha256")
    record["status"] = "mismatch"
    save_record(path, record)
    rows = write_report([run, run], tmp_path / "comparison.csv")
    assert "candidate_over_baseline" not in rows[1]
    with pytest.raises(SystemExit) as rejected:
        main([*args, "--resume", "--leaf-size", "8"])
    assert rejected.value.code == 2
    record["metadata"]["device"] = "cpu"
    save_record(path, record)
    with pytest.raises(ValueError, match="CUDA GPU"):
        write_report([run], tmp_path / "invalid.csv")


def test_suite_filters_apply_to_each_preset_block(capsys):
    assert (
        main(
            [
                "list",
                "--coverage",
                "--suite",
                "saturation",
                "--query",
                "closest_point",
                "--adapter",
                "sengi",
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4 and all("gaussian" in line for line in lines)


def test_run_rejects_cpu_device(tmp_path):
    with pytest.raises(SystemExit) as rejected:
        main(
            ["run", "--adapter", "sengi", "--gpu", "cpu", "--output", str(tmp_path)]
        )
    assert rejected.value.code == 2
    assert not (tmp_path / "run.json").exists()


@pytest.mark.parametrize(
    ("reference", "statuses", "listed_adapter", "status", "code"),
    [
        ([1, 2], [1, 1], "warp", "xfail", 0),
        ([2, 2], [1, 1], "warp", "xpass", 1),
        ([1, 2], [1, 1], "cubql", "mismatch", 1),
        ([1, 1], [1, 1], "warp", "mismatch", 1),
        ([0, 2], [1, 1], "warp", "mismatch", 1),
        ([1, 2], [0, 1], "warp", "mismatch", 1),
        ([1, 2], [-1, 1], "warp", "mismatch", 1),
    ],
)
def test_expected_mismatch_is_strict_through_run_and_resume(
    tmp_path, monkeypatch, capsys, reference, statuses, listed_adapter, status, code
):
    from benchmarks import planner, runner
    from benchmarks.adapters import sengi, warp
    from benchmarks.cases import Case
    from benchmarks.expected_mismatches import ExpectedMismatch, FieldMismatch
    from benchmarks.results import report_rows

    case = Case("count_hits", "sphere", "small", batch_size=2)
    key = planner.workload_id(case)
    reason = "The reference misses a crossing in the first ray."
    expectation = ExpectedMismatch(reason, (0,), (FieldMismatch("value", (1,), (2,)),))
    monkeypatch.setattr(
        runner, "EXPECTED_MISMATCHES", {(key, listed_adapter): expectation}
    )
    monkeypatch.setattr("benchmarks.gpu.selected_device", lambda selector: nullcontext({}))
    monkeypatch.setattr("benchmarks.performance.provenance", lambda *args: {})

    def execute(values, statuses):
        def measurements(geometry, jobs, options, **kwargs):
            for job in jobs:
                yield (
                    job,
                    {"value": np.array(values), "status": np.array(statuses)},
                    [1.0],
                    {"device": "cuda:0", "precision": {"internal": "fp32"}, "launches": 1},
                )

        return measurements

    monkeypatch.setattr(sengi, "execute", execute([2, 2], [1, 1]))
    monkeypatch.setattr(warp, "execute", execute(reference, statuses))
    args = ["run", "--suite", "mesh", "--mesh", "sphere", "--size", "small", "--query", "count_hits", "--count", "2", "--adapter", "sengi,warp", "--repeats", "1"] + ["--output", str(tmp_path)]
    assert main(args) == code
    assert f"'{status}': 1" in capsys.readouterr().out
    anchor, result = report_rows(tmp_path)
    assert result["status"] == status and result["median_ms"] == 1
    assert "sengi_over_reference" not in result and not result["verified"]
    assert result["reason"] == (reason if status in {"xfail", "xpass"} else "")
    if status == "xfail":
        assert anchor["disputed"] and result["disputed"]
        assert anchor["disagreeing_adapters"] == ["warp"]
    monkeypatch.setattr(sengi, "execute", lambda *args: pytest.fail("rerun"))
    monkeypatch.setattr(warp, "execute", lambda *args: pytest.fail("rerun"))
    assert main([*args, "--resume"]) == code
    output = capsys.readouterr().out
    if status == "xpass":
        assert f"XPASS sphere/small count_hits (warp, {key}) {reason}" in output


def test_mesh_baseline_matches_the_saved_sweep():
    import csv
    from argparse import Namespace
    from pathlib import Path

    from benchmarks import planner

    args = Namespace(
        suite=None, order=None, assets=None, adapter=None, params={},
        **dict.fromkeys(("mesh", "size", "query", "workload", "count", "seed", "metric")),
    )
    args.count = [131072, 1048576]
    mesh = planner.plan(args)
    baseline = Path(__file__).resolve().parents[2] / "benchmarks/baselines/mesh-fp32.csv"
    with baseline.open() as stream:
        saved_rows = {(row["case_id"], row["adapter"]): row for row in csv.DictReader(stream)}
    assert len(saved_rows) == 4560
    assert {(cid, adapter) for cid, (_, _, _, adapters) in mesh.items()
            for adapter in adapters} == saved_rows.keys()
    saved = {cid for cid, adapter in saved_rows if adapter == "sengi"}
    assert len(mesh) == 912
    assert mesh.keys() == saved
    assert {case.order for case, *_ in mesh.values()} == {"morton"}
    args.order = "original"
    guards = planner.plan(args)
    assert guards.keys() == {cid + "-original" for cid in saved}
    args.order = None
    args.count = None
    sweep = planner.plan(args)
    sizes = {10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000}
    assert len(sweep) == 4 * 6 * 19 * len(sizes)
    assert {case.batch_size for case, *_ in sweep.values()} == sizes
    largest = {cid: case for cid, (case, *_) in sweep.items() if case.batch_size == max(sizes)}
    groups = list(planner.execution_groups(largest))
    assert len(groups) == len(largest) == 4 * 6 * 19
    assert all(len(group) == 1 for group in groups)
    assert {cid for group in groups for cid in group} == largest.keys()
    args.suite = "baseline"
    recorded = planner.plan(args)
    accepted = planner.acceptance_scope({cid: {"case": vars(entry[0])} for cid, entry in recorded.items()})
    assert {row["case"]["batch_size"] for row in accepted.values()
            if row["case"]["geometry"] == "bunny"} == {10_000, 300_000, 10_000_000}
    assert sum(cid in accepted for cid in sweep) == 4 * 6 * 19 * 3
    assert sweep.keys() <= recorded.keys()
    for cid in sweep:
        ordered = recorded[cid][0]
        original = recorded[cid + "-original"][0]
        assert original.order == "original" and ordered.order == "morton"
        assert planner.workload_id(ordered) == planner.workload_id(original) == cid
    assert all(case.order == "original" for case, primitive, *_ in recorded.values()
               if primitive != "triangles")
    assert {case.batch_size for case, *_ in recorded.values() if case.geometry in
            {"bunny", "armadillo", "sphere", "torus"}} == sizes
    assert any(case.geometry == "segments2" for case, *_ in recorded.values())
    args.suite = "full"
    full = planner.plan(args)
    assert any(case.batch_size == 8192 for case, *_ in full.values())
    assert {case.order for case, *_ in full.values()} == {"original"}


def test_targeted_queries_use_the_same_workloads_as_the_triangle_suite(capsys):
    args = [
        "list",
        "--coverage",
        "--mesh",
        "bunny",
        "--size",
        "small",
        "--query",
        "first_hit,region_count",
        "--adapter",
        "sengi",
    ]
    assert main(args) == 0
    targeted = capsys.readouterr().out
    assert main([*args, "--suite", "mesh"]) == 0
    assert capsys.readouterr().out == targeted
    assert "first_hit euclidean gaussian" in targeted
    assert "region_count euclidean near_surface" in targeted
    assert len(targeted.splitlines()) == 14


@pytest.mark.parametrize("status", ["mismatch", "xfail"])
def test_disagreement_preserves_passing_pairs_and_fp32_filter_requires_visible_peer(
    monkeypatch, status,
):
    from benchmarks import results

    def row(adapter, status, precision, peer=None):
        return {
            "adapter": adapter,
            "status": status,
            "compared_to": peer,
            "case_id": "ray",
            "id": adapter,
            "case": {"batch_size": 1},
            "hardware": {},
            "samples_ms": [2],
            "input_sha256": "i",
            "geometry_sha256": "g",
            "metadata": {"device": "cuda:0", "precision": {"internal": precision},
                         "timing_scope": "resident kernel", "instrumentation": "CUDA graph events",
                         "launches": 1, "warmups": 3, "graph_warmup_ms": 300, "repeats": 5},
        }

    records = [
        row("sengi", "unchecked", "mixed"),
        row("warp", "pass", "fp32", "sengi"),
        row("cubql", status, "fp32", "sengi"),
    ]
    monkeypatch.setattr(results, "load_rows", lambda _: records)
    anchor, passed, mismatch = results.report_rows(None)
    assert all(r["disputed"] for r in (anchor, passed, mismatch))
    assert anchor["verified"] and passed["verified"] and not mismatch["verified"]
    assert passed["sengi_over_reference"] == 1 and "precision" in passed["ratio_note"]
    assert anchor["disagreeing_adapters"] == ["cubql"]
    assert mismatch["disagreeing_adapters"] == ["sengi"]
    filtered = list(results.report_rows(None, fp32_only=True))
    assert len(filtered) == 2
    assert all(r["status"] == "unchecked" and not r["verified"] and not r["disputed"] for r in filtered)


def test_reference_only_anchor_and_resume_observations(tmp_path, monkeypatch):
    from benchmarks.adapters import warp
    from benchmarks.assets import Geometry
    from benchmarks.cases import Case
    from benchmarks.execution import Timing

    geom = Geometry("points3", "1", "points3", {"points": np.zeros((1, 3), np.float32)})
    case = Case("closest_point", geom.name, geom.size, batch_size=1)
    group = [
        ({"adapter": a, "id": a, "case_id": "case"}, case) for a in ("warp", "cubql")
    ]

    def original(geometry, jobs, options):
        for job in jobs:
            yield (
                job,
                {
                    "distance": np.array([np.inf]),
                    "id": np.array([-1]),
                    "status": np.array([0]),
                    "point": np.zeros((1, 3)),
                },
                [1.0],
                {"device": "cuda:0"},
            )

    monkeypatch.setattr(warp, "execute", original)
    from benchmarks import performance
    monkeypatch.setattr(performance.native, "execute", lambda name, *args: original(*args))
    options = Timing(repeats=1)
    performance.execute_group(tmp_path, group, geom, options, False)
    path = tmp_path / "results" / "warp.json"
    saved = json.loads(path.read_text())
    assert saved["compared_to"] == "cubql" and saved["status"] == "pass"
    path.write_bytes((path.parent / "cubql.json").read_bytes())
    with pytest.raises(ValueError, match="corrupt"):
        performance.execute_group(tmp_path, group, geom, options, True)
    saved["observation"]["hit_rate"] = 1.0
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="corrupt"):
        performance.execute_group(tmp_path, group, geom, options, True)
    saved["observation"]["hit_rate"] = 0.0
    path.write_text(json.dumps(saved))
    assert not (tmp_path / "arrays").exists()
    mtime = path.stat().st_mtime_ns
    performance.execute_group(tmp_path, group, geom, options, True)
    assert path.stat().st_mtime_ns == mtime


def test_two_run_report_preserves_unmeasured_status(tmp_path, monkeypatch):
    from benchmarks import results

    record = {
        "adapter": "warp",
        "case_id": "unsupported-query",
        "status": "unsupported",
    }
    monkeypatch.setattr(
        results, "report_rows", lambda root, **kwargs: iter([record.copy()])
    )
    compared = results.write_report(["before", "after"], tmp_path / "comparison.csv")
    assert compared[0]["comparison"] == "unsupported"
    assert "candidate_over_baseline" not in compared[0]


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires a CUDA GPU")
def test_fp32_reference_precision_matches_sengi(tmp_path):
    from benchmarks.results import report_rows

    args = ["run", "--suite", "mesh", "--mesh", "sphere", "--size", "small", "--query", "closest_point", "--count", "8", "--adapter", "sengi,warp", "--repeats", "1"] + ["--output", str(tmp_path)]
    assert main(args) == 0
    candidate, reference = report_rows(tmp_path, fp32_only=True)
    assert candidate["verified"] and reference["verified"]
    assert candidate["precision"]["internal"] == reference["precision"]["internal"] == "fp32"
    assert "precision" not in reference.get("ratio_note", "")


def test_order_selection_and_diagnostic_coverage(capsys):
    selection = [
        "list", "--coverage", "--mesh", "bunny", "--size", "small",
        "--query", "first_hit", "--count", "100000",
    ]
    assert main(selection) == 0
    primary, *fields = capsys.readouterr().out.split()
    assert "morton" in fields and "cubql" in fields
    assert main([*selection, "--order", "presorted"]) == 0
    row = capsys.readouterr().out
    assert row.startswith(primary + "-presorted ")
    assert "presorted sengi | warp" in row and "cubql" not in row
    assert main([*selection, "--suite", "baseline"]) == 0
    both = capsys.readouterr().out.splitlines()
    assert [row.split()[0] for row in both] == [primary, primary + "-original"]
    for args in (["--mesh", "points3", "--size", "1024", "--order", "morton"],
                 ["--adapter", "cubql", "--order", "presorted"]):
        with pytest.raises(SystemExit) as exc:
            main([*selection, *args])
        assert exc.value.code == 2


@pytest.mark.parametrize("widths", [(3, 1, 1, 1), (2, 1), (4, 4, 1, 1)])
def test_morton_moves_only_varying_inputs_and_restores_raw_words(widths):
    from benchmarks.morton_order import ordered_launch
    from benchmarks.timing import Launch

    # Exercise row transport only, without computing any benchmark answers.
    rows = {
        "origins": np.arange(9, dtype=np.float32).reshape(3, 3),
        "directions": np.ones((3, 3), dtype=np.float32),
        "min_t": np.array([0., -0., 0.], dtype=np.float32),
        "max_t": np.full(3, np.inf, dtype=np.float32),
        "excluded": np.full(3, -1, dtype=np.int32),
    }
    inputs = [wp.array(a, device="cpu") for a in rows.values()]
    payloads = [
        np.arange(3 * w, dtype=np.uint32).reshape(3, w) + np.uint32(0xffc00001 + k)
        for k, w in enumerate(widths)
    ]
    outputs = [wp.array(a, device="cpu") for a in payloads]
    query = Launch(None, inputs, outputs, 3, wp.get_device("cpu"), 64)
    ordered = ordered_launch(query, rows, "morton")
    assert len(ordered.inputs) == 2
    for k in (1, 3, 4):
        assert ordered.query.inputs[k] is inputs[k]
    permutation = np.array([2, 0, 1], dtype=np.int32)
    ids = wp.array(permutation, device="cpu")
    ordered.gather(ids)
    ordered.restore(ids)
    for source, target in zip(rows.values(), ordered.query.inputs, strict=True):
        np.testing.assert_array_equal(target.numpy().view(np.uint32), source[permutation].view(np.uint32))
    for source, target in zip(payloads, ordered.outputs, strict=True):
        np.testing.assert_array_equal(target.numpy()[permutation], source)


@pytest.mark.parametrize("adapter", ["cubql", "fcpw"])
def test_morton_closest_requires_device_status(tmp_path, adapter):
    from benchmarks.adapters.native import _decode
    from benchmarks.assets import Geometry
    from benchmarks.cases import Case
    from benchmarks.execution import Job

    geometry = Geometry("sphere", "small", "triangles", {})
    job = Job(Case("closest_point", "sphere", "small", batch_size=1, order="morton"), {}, "mesh")
    prefix = tmp_path / "mesh"
    if adapter == "fcpw":
        np.zeros(10, np.uint32).tofile(prefix.with_suffix(".bin"))
    else:
        for suffix, size in ((".ids", 1), (".dist", 1), (".points", 3)):
            np.zeros(size, np.uint32).tofile(prefix.with_suffix(suffix))
    with pytest.raises(FileNotFoundError):
        _decode(adapter, geometry, job, prefix)
    # Keep even an inconsistent status visible to the validator.
    np.array([-1], np.int32).tofile(prefix.with_suffix(".status"))
    result = _decode(adapter, geometry, job, prefix)
    assert result["id"][0] == 0 and result["status"][0] == -1


def test_native_fixture_uses_one_order_per_group(tmp_path):
    from dataclasses import replace

    from benchmarks.adapters.native import _write_fixture
    from benchmarks.assets import Geometry
    from benchmarks.cases import Case
    from benchmarks.execution import Job, Timing

    geometry = Geometry("sphere", "small", "triangles", {})
    case = Case("closest_point", "sphere", "small", batch_size=2, order="morton")
    job = Job(case, {"points": np.zeros((2, 3), np.float32)}, "mesh")
    guard = Job(replace(case, order="original"), job.inputs, "mesh-original")
    for item in (job, guard):
        root = tmp_path / item.key
        root.mkdir()
        duration = 300 if item is job else 0
        _write_fixture(root, geometry, [item], Timing(graph_warmup_ms=duration), 128)
        manifest = (root / "manifest.tsv").read_text()
        assert manifest.splitlines()[0].split() == [
            "sengi-native-2", "128", "1", "1", "3", "4", str(duration)
        ]
        assert ("query_order\tmorton" in manifest) == (item is job)
    with pytest.raises(ValueError, match="one order"):
        _write_fixture(tmp_path, geometry, [job, guard], Timing(), 128)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires a CUDA GPU")
def test_boundary_preparation_shared_across_groups_and_orders(tmp_path, monkeypatch):
    from benchmarks import storage
    from benchmarks.adapters import sengi

    calls = []
    prepare = sengi.boundary_data

    def track(index, source, cases):
        calls.append({case.query for case in cases})
        return prepare(index, source, cases)

    monkeypatch.setattr(sengi, "boundary_data", track)
    monkeypatch.setattr(storage, "GROUP_BYTES", 1)
    args = [
        "run", "--suite", "baseline", "--mesh", "sphere", "--size", "small",
        "--query", "sample_boundary,robin_radius", "--adapter", "sengi",
        "--count", "257", "--output", str(tmp_path),
    ]
    assert main(args) == 0
    rows = list(load_rows(tmp_path))
    assert calls == [{"sample_boundary", "robin_radius"}]
    assert len({row["metadata"]["boundary_ms"] for row in rows}) == 1
    assert len(rows) == 6
    for row in rows:
        case = row["case"]
        pair = [r for r in rows if r["case"]["query"] == case["query"]
                and r["case"]["workload"] == case["workload"]]
        assert {row["case"]["order"] for row in pair} == {"original", "morton"}
        assert len({row["output_sha256"] for row in pair}) == 1


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires a CUDA GPU")
def test_morton_modes_restore_gpu_results(tmp_path):
    from benchmarks.execution import TIMING_SCOPES

    original = {}
    for mode in ("original", "morton", "presorted"):
        path = tmp_path / mode
        args = [
            "run", "--mesh", "sphere", "--size", "small",
            "--query", "closest_point,all_hits,aabb_overlap,nearest_selected,sample_boundary",
            "--adapter", "sengi", "--count", "257", "--repeats", "1",
        ]
        assert main([*args, "--order", mode, "--output", str(path)]) == 0
        for row in load_rows(path):
            assert row["metadata"]["timing_scope"] == TIMING_SCOPES[mode]
            key = row["case"]["query"]
            if mode == "original":
                original[key] = row["output_sha256"]
            else:
                assert row["output_sha256"] == original[key]


def test_replay_plan_limits_adapters_and_size(capsys):
    selection = ["list", "--coverage", "--suite", "replay"]
    assert main(selection) == 0
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 4 * 6 * 19
    assert all(" 8192 original " in row and "optix" not in row for row in rows)
    assert {row.split()[1] for row in rows} == {"bunny", "armadillo", "sphere", "torus"}
    assert len({tuple(row.split()[1:4]) for row in rows}) == len(rows)
    assert main([*selection, "--mesh", "bunny,armadillo", "--size", "medium"]) == 0
    fast = capsys.readouterr().out.splitlines()
    assert len(fast) == 2 * 19 and set(fast) <= set(rows)
    assert all(row.endswith("original sengi") for row in rows)
    with pytest.raises(SystemExit):
        main([*selection, "--adapter", "sengi,warp"])
    with pytest.raises(SystemExit):
        main([*selection, "--order", "morton"])


def test_replay_reuses_gpu_snapshot_and_rejects_unexplained_changes(
    tmp_path, monkeypatch, capsys
):
    from types import SimpleNamespace

    from benchmarks import replay as replay_module
    from benchmarks import runner
    from benchmarks.adapters import sengi, warp
    from benchmarks.storage import save_record

    monkeypatch.setattr("benchmarks.gpu.selected_device", lambda selector: nullcontext({}))
    # Exercise all 24 fixture selections without materializing the large meshes.
    load = runner.load_fixture
    monkeypatch.setattr(
        runner, "load_fixture",
        lambda key, **kwargs: load((key[0], "small", *key[2:]), **kwargs),
    )

    def measurements(geometry, jobs, options, *, prepared):
        for job in jobs:
            outputs = {
                "value": np.tile(np.array([1, 0], np.int32), 4096),
                "status": np.tile(np.array([1, 0], np.int32), 4096),
            }
            yield (
                job,
                outputs,
                [1.0],
                {"device": "cuda:0", "precision": {"internal": "fp32"}, "launches": 1},
            )

    monkeypatch.setattr(sengi, "execute", measurements)
    monkeypatch.setattr(warp, "execute", lambda *args: pytest.fail("reference run"))
    args = [
        "run",
        "--suite",
        "replay",
        "--query",
        "aabb_overlap",
        "--adapter",
        "sengi",
        "--repeats",
        "1",
    ]
    with pytest.raises(SystemExit):
        main([*args, "--count", "2", "--output", str(tmp_path)])
    assert main([*args, "--output", str(tmp_path)]) == 0
    rows = list(load_rows(tmp_path))
    assert len(rows) == 24 and {r["adapter"] for r in rows} == {"sengi"}
    capsys.readouterr()
    monkeypatch.setattr(
        runner, "load_fixture", lambda *args, **kwargs: pytest.fail("regenerated mesh")
    )
    monkeypatch.setattr(
        runner.workloads, "make_inputs", lambda *args: pytest.fail("regenerated inputs")
    )
    launch = SimpleNamespace(outputs=[])
    monkeypatch.setattr(
        sengi,
        "resident_launches",
        lambda geom, jobs, opts: [(job, launch, {}) for job in jobs],
    )
    result = [0, 0, 0, 0]
    monkeypatch.setattr(replay_module, "compare_launch", lambda *args: result)
    replay = ["replay", "--snapshot", str(tmp_path)]
    check = [*replay, "--query", "aabb_overlap"]
    assert main([*check, "--slow"]) == 0
    assert "'identical': 24" in capsys.readouterr().out
    slow_only = tmp_path / "results" / (rows[0]["id"] + ".json")
    slow_only.write_text("invalid JSON")
    assert main(check) == 0
    assert "'identical': 2" in capsys.readouterr().out
    slow_only.unlink()
    with pytest.raises(SystemExit):
        main([*check, "--slow"])
    assert "needs a completed Sengi snapshot" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(replay)
    assert "incomplete fast snapshot" in capsys.readouterr().err
    result[:] = [1, 0, 1, 0]
    assert main(check) == 1
    assert "Morton restoration" in capsys.readouterr().out
    result[:] = [0, 1, 0, 1]
    assert main(check) == 1
    assert "'changed': 2" in capsys.readouterr().out
    result[:] = [0, 0, 0, 0]
    with pytest.raises(SystemExit):
        main([*replay, "--query", "knn"])
    with pytest.raises(SystemExit):
        main([*check, "--gpu", "cpu"])
    manifest = tmp_path / "run.json"
    snapshot = json.loads(manifest.read_text())
    snapshot["settings"]["arithmetic"] = "cfp32"
    snapshot.pop("record_sha256")
    save_record(manifest, snapshot)
    with pytest.raises(SystemExit):
        main(check)
    assert "arithmetic differs" in capsys.readouterr().err
    snapshot["settings"]["arithmetic"] = "fp32"
    snapshot["provenance"]["sources"]["benchmarks/workloads.py"] = "stale"
    save_record(manifest, snapshot)
    with pytest.raises(SystemExit):
        main(check)
    assert "snapshot fixture changed" in capsys.readouterr().err


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires a CUDA GPU")
@pytest.mark.parametrize("arithmetic", ["fp32", "cfp32"])
def test_replay_original_and_morton_on_gpu(tmp_path, capsys, arithmetic):
    queries = "closest_point,nearest_selected,all_hits"
    args = [
        "run",
        "--suite",
        "replay",
        "--arithmetic",
        arithmetic,
        "--mesh",
        "bunny,armadillo",
        "--size",
        "medium",
        "--query",
        queries,
        "--adapter",
        "sengi",
        "--repeats",
        "1",
    ]
    assert main([*args, "--output", str(tmp_path)]) == 0
    assert main([*args, "--output", str(tmp_path), "--resume"]) == 0
    capsys.readouterr()
    assert main(["replay", "--snapshot", str(tmp_path), "--query", queries]) == 0
    assert "'identical': 6" in capsys.readouterr().out


def test_resume_recovers_sengi_anchor_before_reusing_references(tmp_path, monkeypatch):
    from benchmarks import performance
    from benchmarks.assets import Geometry
    from benchmarks.cases import Case
    from benchmarks.execution import Timing
    from benchmarks.storage import read_record

    case = Case("aabb_overlap", "points3", "2", batch_size=2)
    geometry = Geometry("points3", "2", "points3", {"points": np.zeros((2, 3), np.float32)})
    group = [({"case_id": "case", "adapter": name, "id": name}, case)
             for name in ("sengi", "cubql", "fcpw")]
    phase = 0
    calls = []

    def measurements(name, geometry, jobs, options, **kwargs):
        if name == "sengi" and phase == 0:
            raise RuntimeError("interrupted Sengi adapter")
        if name == "cubql" and phase == 1:
            raise KeyboardInterrupt
        for job in jobs:
            values = np.array([1, int(name == "sengi")], np.int32)
            launches = 32 if name == "sengi" else options.launches
            if options.repeats:
                calls.append((name, launches))
            yield job, {"value": values, "status": values}, [1.0], {
                "device": "cuda:0", "launches": launches,
            }

    monkeypatch.setattr(performance.runner, "adapter_results", measurements)

    def run_group():
        performance.execute_group(tmp_path, group, geometry, Timing(repeats=1),
                                  phase > 0, calibrate=True)

    def result(name):
        return read_record(tmp_path / "results" / (name + ".json"))

    run_group()
    assert result("sengi")["status"] == "failed"
    assert result("fcpw")["compared_to"] == "cubql"
    calls.clear()
    phase = 1
    with pytest.raises(KeyboardInterrupt):
        run_group()
    assert result("sengi")["status"] == "unchecked"
    assert result("fcpw")["status"] == "pending"
    phase = 2
    run_group()
    assert calls == [(name, 32) for name in ("sengi", "cubql", "fcpw")]
    for name in ("cubql", "fcpw"):
        assert result(name)["compared_to"] == "sengi"
        assert result(name)["status"] == "mismatch"


def test_cross_device_report_is_exploratory(tmp_path, monkeypatch):
    from benchmarks import results

    def rows(root, **kwargs):
        yield {"case_id": "case", "adapter": "sengi", "hardware": {"uuid": root},
               "median_ms": 1.0, "verified": True}

    monkeypatch.setattr(results, "report_rows", rows)
    (row,) = results.write_report(["GPU-A", "GPU-B"], tmp_path / "report.csv")
    assert row["comparison"] == "exploratory: different GPU UUID"
    assert "candidate_over_baseline" not in row
