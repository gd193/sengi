import sys
from pathlib import Path
from shutil import which
from subprocess import run

import pytest
import warp as wp

from benchmarks import changed, discovery, gpu, ledger, processes, recording, regression


def test_regression_requires_three_independent_medians():
    base = {"median_ms": 1.0, "mad_ms": 0.05}
    assert regression.verdict(base, {"run_medians_ms": [1.01]}) == "inconclusive"
    assert regression.verdict(base, {"run_medians_ms": [1.2]}) == "directionally slower"
    assert regression.verdict(base, {"run_medians_ms": [0.8]}) == "directionally faster"
    assert regression.verdict(base, {"run_medians_ms": [1.2, 1.2]}) == "same"
    assert regression.verdict(base, {"run_medians_ms": [1.2, 1.2, 1.07]}) == "same"
    assert regression.verdict(base, {"run_medians_ms": [1.2, 1.2, 1.2]}) == "regression"
    assert regression.verdict(base, {"run_medians_ms": [0.8, 0.8, 0.8]}) == "faster"


def _write(root, name, content=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _git(root, *args):
    run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def test_ledger_hashes_worktree_without_changing_user_index(tmp_path):
    _git(tmp_path, "init")
    _write(tmp_path, ".gitignore", "ignored\n")
    _write(tmp_path, "tracked", "a")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "fixture")
    before = ledger.tree_hash(tmp_path)
    _git(tmp_path, "update-index", "--assume-unchanged", "tracked")
    index = (tmp_path / ".git/index").read_bytes()
    _write(tmp_path, "ignored", "ignored")
    assert ledger.tree_hash(tmp_path) == before
    _write(tmp_path, "untracked", "new")
    after = ledger.tree_hash(tmp_path)
    assert after != before
    _write(tmp_path, "tracked", "b")
    assert ledger.tree_hash(tmp_path) != after
    assert (tmp_path / ".git/index").read_bytes() == index


def test_ledger_hashes_skip_worktree_file(tmp_path):
    _git(tmp_path, "init")
    _write(tmp_path, "tracked", "a")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "fixture")
    before = ledger.tree_hash(tmp_path)
    _git(tmp_path, "update-index", "--skip-worktree", "tracked")
    _write(tmp_path, "tracked", "b")
    assert ledger.tree_hash(tmp_path) != before


def test_cubin_fingerprint_includes_initialized_constant(tmp_path):
    from benchmarks.codegen import cuobjdump, inspect_cubin

    ptxas = which("ptxas") or Path(sys.executable).with_name("ptxas")
    if not Path(ptxas).is_file() or not wp.is_cuda_available():
        pytest.skip("CUDA and ptxas are required to assemble a cubin")
    try:
        cuobjdump()
    except ValueError:
        pytest.skip("cuobjdump is required to inspect a cubin")
    arch = wp.get_device("cuda:0").get_cuda_compile_arch()
    source = tmp_path / "coefficient.ptx"
    cubin = source.with_suffix(".cubin")

    def fingerprint(coefficient):
        source.write_text(f"""
.version 7.8
.target sm_{arch}
.address_size 64

.visible .const .align 4 .f32 coefficient = {coefficient};
.visible .entry scale(.param .u64 input, .param .u64 output)
{{
    .reg .u64 %addr_in, %addr_out;
    .reg .f32 %value, %coefficient;
    ld.param.u64 %addr_in, [input];
    ld.param.u64 %addr_out, [output];
    ld.global.f32 %value, [%addr_in];
    ld.const.f32 %coefficient, [coefficient];
    mul.f32 %value, %value, %coefficient;
    st.global.f32 [%addr_out], %value;
    ret;
}}
""")
        run([ptxas, "-arch", f"sm_{arch}", source, "-o", cubin], check=True)
        return inspect_cubin(cubin)[0]

    old, new = fingerprint("0f3f800000"), fingerprint("0f40000000")
    assert old.pop("runtime_data") != new.pop("runtime_data")
    assert old == new


def test_incremental_scope_uses_kernel_and_fixture_identity():
    previous = {
        "cases": {
            cid: {
                "geometry_sha256": "same",
                "generator": "same",
                "index_sha256": "same",
            }
            for cid in ("same", "inputs", "index", "kernel")
        },
        "codegen": {
            "plan": {
                key: {"ordering_sha256": None}
                for key in ("same", "inputs", "index", "kernel")
            },
            "cases": {
                "same": "original",
                "inputs": "original",
                "index": "original",
                "kernel": "original",
            },
            "kernels": {"original": ["original instructions"]},
        },
    }
    candidate = {
        "cases": {
            "same": "renamed",
            "inputs": "renamed",
            "index": "renamed",
            "kernel": "changed",
            "new": "renamed",
        },
        "kernels": {
            "renamed": ["original instructions"],
            "changed": ["new instructions"],
        },
        "plan": {
            key: {"ordering_sha256": None}
            for key in ("same", "inputs", "index", "kernel", "new")
        },
    }
    inputs = {
        cid: {"geometry_sha256": "same", "generator": "same", "index_sha256": "same"}
        for cid in candidate["plan"]
    }
    inputs["inputs"]["generator"] = "changed"
    inputs["index"]["index_sha256"] = "changed"
    retime, same_inputs = discovery.case_scope(previous, candidate, inputs)
    assert retime.keys() == {"inputs", "index", "kernel", "new"}
    assert same_inputs == {"same", "index", "kernel"}
    candidate["plan"]["same"] = {"ordering_sha256": "new-sort"}
    retime, _ = discovery.case_scope(previous, candidate, inputs)
    assert "same" in retime


def test_incremental_requires_positive_reference_identity():
    old = {"identity": "same", "median_ms": 1.0, "output_sha256": "hash"}
    unattested = {"median_ms": 1.0, "output_sha256": "hash"}
    previous = {
        "cases": {
            "case": {"references": {"cubql": old, "fcpw": old, "warp": unattested}}
        }
    }
    plan = {
        "case": {
            "primitive": "triangles",
            "ordering_sha256": None,
            "references": ["cubql", "fcpw", "warp"],
        }
    }
    identities = {
        ("cubql", "triangles"): "same",
        ("fcpw", "triangles"): "new",
        ("warp", "triangles"): "new",
    }
    refresh, inherited = discovery.reference_scope(plan, previous, {"case"}, identities)
    assert refresh == {"case": ["fcpw", "warp"]}
    assert inherited == {"case": {"cubql": old}}
    refresh, inherited = discovery.reference_scope(plan, previous, set(), identities)
    assert refresh == {"case": ["cubql", "fcpw", "warp"]}
    assert inherited == {}


def test_checkpoints_are_bounded_and_integrity_checked(tmp_path):
    from benchmarks.storage import budget, read_record, save_record

    path = tmp_path / "result"
    with budget(tmp_path, 200):
        save_record(path, {"ms": 3})
        with pytest.raises(ValueError, match="budget"):
            save_record(path, {"more": "x" * 200})
    assert read_record(path) == {"ms": 3}
    path.write_text(path.read_text().replace('"ms":3', '"ms":4'))
    with pytest.raises(ValueError, match="corrupt"):
        read_record(path)


def test_timing_workers_freeze_probe_tier_and_reject_drift(monkeypatch, tmp_path):
    requests = []

    def worker(mode, request, source, staging, *, gpu):
        requests.append(request["launches"].copy())
        if len(requests) == 1:
            return {
                "cases": {"case": {"metadata": {"launches": 32}}},
                "drift": [],
            }
        return {"cases": {}, "drift": [{"control": "memory_copy", "change_pct": 5.0}]}

    monkeypatch.setattr(processes, "worker", worker)
    results, issues = processes.timings(
        tmp_path,
        tmp_path,
        {"case": {}},
        tmp_path,
        3,
        gpu=None,
        checkpoints=tmp_path / "passes",
        budget_root=tmp_path,
        anchor={"memory_copy": {"median_ms": 1.0}},
    )
    assert requests == [{}, {"case": 32}]
    assert len(results) == 2
    assert issues == [{"run": 2, "control": "memory_copy", "change_pct": 5.0}]


def test_control_samples_resolve_the_drift_threshold():
    from benchmarks.controls import control_record

    metadata = {"launches": 100, "sm_clock_mhz": [2010, 2010]}
    with pytest.raises(ValueError, match="at least 1 ms"):
        control_record([0.011, 0.009], metadata)
    assert control_record([0.011, 0.01], metadata)["launches"] == 100


def test_changed_rejects_external_scope():
    from benchmarks import cli

    for command in (["changed", "--acceptance"], ["replay"]):
        with pytest.raises(SystemExit):
            cli.main([*command, "--scope-from", "untrusted.json"])


@pytest.mark.parametrize("layout_change", [False, True])
def test_focused_experiment_times_despite_rough_estimate(
    tmp_path, monkeypatch, capsys, layout_change
):
    from types import SimpleNamespace

    state = tmp_path / "tree" / "env" / "changed" / "base" / "manifest"
    hardware = {"cuda_toolkit": [13, 4]}
    candidate = {
        "hardware": hardware,
        "cases": {"a": "k", "b": "k"},
        "kernels": {"k": []},
        "plan": {"a": {"case": "first"}, "b": {"case": "second"}},
    }
    baseline = candidate | {"cases": {}, "kernels": {}}
    base = {
        "commit": "base",
        "codegen": baseline,
        "cases": {},
        "wall_seconds": {},
        "retimed_cases": 1,
        "timing_wall_seconds": 903,
    }
    args = SimpleNamespace(experiment="b", arithmetic="fp32", force_drift=False)
    candidate.update(
        cases={"b": "k"},
        plan={"b": {"case": "second", "ordering_sha256": None}},
        inspection_seconds=1,
    )
    args.codegen_only = False
    base.update(controls={})

    if layout_change:
        base["codegen"] = candidate
    fixture = {
        "geometry_sha256": "geometry",
        "generator": "same",
        "index_sha256": "aligned",
    }
    base["cases"]["b"] = fixture | {
        "index_sha256": "original",
        "median_ms": 1,
        "launches": 1,
        "references": {},
        "checks_by_digest": {},
    }

    def fixtures(mode, config, *args, **kwargs):
        assert mode == "fixtures" and set(config["cases"]) == {"b"}
        return {"cases": {"b": fixture}}

    monkeypatch.setattr(processes, "worker", fixtures)

    class Started(Exception):
        pass

    def start(*args, **kwargs):
        raise Started

    monkeypatch.setattr(processes, "timings", start)
    monkeypatch.setattr(recording, "preflight_storage", lambda *args: None)
    with pytest.raises(Started):
        changed._compare(
            args,
            base,
            {},
            None,
            tmp_path,
            0.0,
            state,
            "experiment",
            gpu=None,
            focused=candidate,
        )
    output = capsys.readouterr().out
    assert (
        "Experiment b second" in output
        and "301.0 s" in output
        and "first" not in output
    )


def test_experiment_cli_limits_the_process_group(monkeypatch):
    from benchmarks import cli

    monkeypatch.setattr(cli, "monotonic", lambda: 102.0)

    def check_wrapper(program, argv):
        assert program == "timeout"
        assert "--kill-after=10s" in argv and "288.000s" in argv
        assert argv[-3:] == ["changed", "--experiment", "case"]
        raise SystemExit(0)

    monkeypatch.setattr(cli.os, "execvp", check_wrapper)
    with pytest.raises(SystemExit) as result:
        cli.main(["changed", "--experiment", "case"], started=100)
    assert result.value.code == 0
    with pytest.raises(SystemExit) as result:
        cli.main(["changed"])
    assert result.value.code == 2


def test_main_baselines_are_recorded_and_selected_by_mode(tmp_path, monkeypatch):
    import json

    from benchmarks import cli
    from benchmarks.results import write_json

    monkeypatch.setattr(changed, "work_root", lambda: tmp_path)
    monkeypatch.setattr(recording, "_worktree", lambda commit: changed.ROOT)
    monkeypatch.setattr(
        changed, "git", lambda *args: "" if args[0] == "rev-list" else "main-commit"
    )
    hardware = {
        "uuid": "GPU-B",
        "name": "B",
        "compute_cap": "8.6",
        "cuda_toolkit": [13, 4],
    }
    other = hardware | {"uuid": "GPU-A"}
    devices = [("7", other), ("3", hardware)]
    monkeypatch.setattr(gpu, "visible_gpus", lambda: devices)
    monkeypatch.setattr(gpu, "_idle", lambda uuid: True)
    monkeypatch.setattr(gpu, "work_root", lambda: tmp_path)
    monkeypatch.setattr(changed, "tree_hash", lambda *args: "tree")
    monkeypatch.setattr(recording, "tree_hash", changed.tree_hash)
    monkeypatch.setattr(recording, "git", changed.git)
    monkeypatch.setattr(
        changed, "record_path", lambda **kwargs: tmp_path / "tree" / "env"
    )
    worker_modes = []

    def worker(mode, config, *args, **kwargs):
        assert kwargs["gpu"].uuid == "GPU-B"
        worker_modes.append((mode, config["arithmetic"]))
        if mode == "codegen":
            return {
                "arithmetic": config["arithmetic"],
                "hardware": hardware,
                "wall_seconds": 0,
                "plan": {},
                "kernels": {},
                "cases": {},
            }
        if mode == "fixtures":
            return {"cases": {}}
        pytest.fail(f"unexpected worker {mode}")

    def timings(*args, arithmetic, **kwargs):
        assert kwargs["gpu"].uuid == "GPU-B"
        worker_modes.append(("timing", arithmetic))
        return [{"controls": {"control": {"samples_ms": [1]}}, "wall_seconds": 0}], []

    monkeypatch.setattr(processes, "worker", worker)
    monkeypatch.setattr(processes, "timings", timings)
    for mode in ("fp32", "cfp32"):
        assert (
            cli.main(
                ["changed", "--record-baseline", "--gpu", "3", "--arithmetic", mode]
            )
            == 0
        )
        assert cli.main(["changed", "--acceptance", "--arithmetic", mode]) == 0
    assert worker_modes == [
        (phase, mode)
        for mode in ("fp32", "cfp32")
        for phase in ("codegen", "timing", "codegen", "fixtures")
    ]
    root = tmp_path / "sengi-baselines"
    (fp32_path,) = (root / "fp32" / "GPU-B").glob("*/main-commit/baseline.json")
    fp32 = json.loads(fp32_path.read_text())
    (manifest,) = (root / "cfp32" / "GPU-B").glob("*/main-commit/baseline.json")
    assert fp32["environment"]["gpu"] == hardware
    with pytest.raises(SystemExit):
        cli.main(["changed", "--acceptance", "--gpu", "GPU-A"])
    with monkeypatch.context() as patch:
        patch.setattr(discovery, "protocol_identity", lambda: "different")
        with pytest.raises(SystemExit):
            cli.main(["changed", "--acceptance"])

    assert fp32["codegen"]["arithmetic"] == "fp32"
    assert json.loads(manifest.read_text())["codegen"]["arithmetic"] == "cfp32"
    write_json(manifest, fp32)
    with pytest.raises(SystemExit) as result:
        cli.main(["changed", "--acceptance", "--arithmetic", "cfp32"])
    assert result.value.code == 2


def test_changed_requires_matched_query_timing_scopes():
    from dataclasses import asdict

    from benchmarks.cases import Case
    from benchmarks.changed_worker import sample_record
    from benchmarks.execution import TIMING_SCOPES

    case = asdict(Case("closest_point", "bunny", "small", order="morton"))
    metadata = {
        "device": "cuda:0",
        "timing_scope": TIMING_SCOPES["morton"],
        "instrumentation": "CUDA graph events",
        "launches": 1,
        "warmups": 3,
        "graph_warmup_ms": 300,
        "repeats": 5,
    }
    with pytest.raises(ValueError, match="timing scope"):
        sample_record([1.0], metadata, "original", 1)
    legacy = dict(metadata, timing_scope="resident Morton sort, gather, query and scatter")
    with pytest.raises(ValueError, match="timing scope"):
        sample_record([1.0], legacy, "morton", 1)
    valid = sample_record([1.0], metadata, "morton", 1)
    run = dict(valid, checks={"warp": {"status": "pass"}}, validation="identical")
    base = dict(
        valid,
        mad_ms=0.0,
        launches=1,
        run_medians_ms=[1.0] * 3,
        order="morton",
        references={"warp": valid},
        disputed_references=[],
    )
    row = regression.row(case, [run], base)
    assert (
        row["order"] == "morton"
        and row["references"]["warp"]["sengi_over_reference"] == 1
    )
    with pytest.raises(ValueError, match="query orders differ"):
        regression.row(case, [run], base | {"order": "original"})
    run["metadata"] = dict(metadata, instrumentation="CUDA stream events")
    assert (
        "sengi_over_reference"
        not in regression.row(case, [run], base)["references"]["warp"]
    )


def test_changed_answer_replays_only_when_needed(monkeypatch):
    from types import SimpleNamespace

    from benchmarks import changed_worker as worker

    row = {"geometry_sha256": "mesh", "input_sha256": "inputs", "output_sha256": "same"}
    checks = {"warp": {"status": "pass"}}
    base = dict(row, checks_by_digest={"same": checks})
    refs = {"warp": {"output_sha256": "reference"}}
    config = {"baseline_cases": {"case": base}, "recording": False}
    job = SimpleNamespace(key="case")
    reads = []
    monkeypatch.setattr(worker.runner, "reproduce", lambda *args: reads.append(args[0]))
    monkeypatch.setattr(
        worker.runner,
        "check_answers",
        lambda *args, **kwargs: ("pass" if args[-1] == "sengi" else "unchecked", {}, ""),
    )

    def validate(**changes):
        return worker.validate_outputs(
            config, None, job, {}, row | changes, refs, SimpleNamespace(arithmetic="fp32")
        )["validation"]

    assert validate() == "identical"
    assert validate(input_sha256="different") == "fixture changed"
    checks["warp"]["status"] = "mismatch"
    assert validate() == "carried dispute"
    checks["warp"]["detail"] = {"dispute_sha256": "same dispute"}

    def replay(signature):
        patch.setattr(
            worker,
            "compare",
            lambda *args: {
                "status": "mismatch",
                "detail": {"dispute_sha256": signature},
            },
        )
        return validate(output_sha256="changed")

    with monkeypatch.context() as patch:
        assert replay("same dispute") == "carried dispute"
        assert replay("other dispute") == "mismatch"
        assert replay(None) == "mismatch"
    reads.clear()
    checks.clear()
    assert validate() == "unchecked"
    assert not reads
    assert validate(output_sha256="changed") == "reference validated"
    assert reads == ["warp"]
    refs.clear()
    assert validate(output_sha256="changed") == "unverified change"


def test_recording_streams_references_once_and_resumes_each_case(tmp_path, monkeypatch):
    from dataclasses import asdict

    import numpy as np

    from benchmarks import changed_worker as worker
    from benchmarks.cases import Case
    from benchmarks.execution import TIMING_SCOPES, Timing

    case = Case("aabb_overlap", "points3", "2", batch_size=2)
    cases = {"one": {"case": asdict(case), "generator": "version"}}
    timing = {
        "device": "cuda:0",
        "timing_scope": TIMING_SCOPES["original"],
        "launches": 32,
        "warmups": 3,
        "graph_warmup_ms": 300,
        "repeats": 5,
        "index_sha256": "packed",
        "instrumentation": "CUDA graph events",
    }
    outputs = {"value": np.array([0, 1]), "status": np.array([0, 1])}
    calls = []

    def fixture_adapter(name, geometry, jobs, options, **kwargs):
        calls.append((name, options.launches, options.repeats))
        for job in jobs:
            yield job, outputs, [1.0] * options.repeats, timing

    def execute(mode, config, *args, **kwargs):
        assert mode == "timing"
        return worker.execute(config, Timing(repeats=5, warmups=3))

    monkeypatch.setattr(processes, "worker", execute)
    monkeypatch.setattr(worker, "adapter_results", fixture_adapter)
    monkeypatch.setattr(worker.runner, "adapter_results", fixture_adapter)
    monkeypatch.setattr(worker, "preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "controls_run", lambda options: {"controls": {}})

    def record():
        return processes.timings(
            tmp_path,
            tmp_path,
            cases,
            tmp_path,
            3,
            gpu=None,
            anchor=None,
            recording=True,
            budget_root=tmp_path,
            checkpoints=tmp_path / "recording" / "tree" / "full",
            refresh={"one": ["warp"]},
        )

    runs, issues = record()
    assert not issues
    assert calls == [("sengi", 1, 5), ("warp", 32, 5), ("sengi", 1, 5), ("sengi", 1, 5)]
    assert [r["cases"]["one"]["validation"] for r in runs] == [
        "reference validated",
        "identical",
        "identical",
    ]
    assert not list(tmp_path.rglob("*.npz"))
    calls.clear()
    record()
    assert not calls


def test_reproduction_is_untimed_and_rejects_digest_drift(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from benchmarks import runner
    from benchmarks.execution import Timing
    from benchmarks.results import array_digest

    answers = {"value": np.array([1])}
    record = {"output_sha256": array_digest(answers)}

    def replay(name, geometry, jobs, options):
        assert options.repeats == 0
        yield jobs[0], answers, [], {}

    monkeypatch.setattr(runner, "adapter_results", replay)
    job = SimpleNamespace(key="test")
    assert runner.reproduce("warp", None, job, Timing(), record) is answers
    answers["value"][0] = 0
    with pytest.raises(ValueError, match="did not reproduce"):
        runner.reproduce("warp", None, job, Timing(), record)


def test_large_batch_restoration_uses_paired_or_unchanged_original():
    plan = {"primary": {"case": {"order": "morton"}}}
    baseline = {"cases": {"primary-original": {"checks_by_digest": {"previous": {}}}}}
    recording.verify_orders(plan, {"primary": "previous"}, baseline)
    recording.verify_orders(
        plan, {"primary": "new", "primary-original": "new"}, baseline
    )
    with pytest.raises(ValueError, match="restoration"):
        recording.verify_orders(plan, {"primary": "new"}, baseline)


@pytest.mark.parametrize("recording_pass", [False, True])
def test_partial_pass_binds_controls_and_case_identity(
    tmp_path, monkeypatch, recording_pass
):
    from dataclasses import asdict

    from benchmarks import changed_worker as worker
    from benchmarks.cases import Case
    from benchmarks.execution import Timing

    case = Case("aabb_overlap", "points3", "2", batch_size=2)
    entries = {cid: {"case": asdict(case)} for cid in ("one", "two")}
    controls = {"copy": {"samples_ms": [1.0]}}
    calls = []

    def measure(config, geometry, geometry_sha, job, *args):
        calls.append(job.key)
        if calls == ["one", "two"]:
            raise KeyboardInterrupt
        return {
            "metadata": {"launches": 1},
            "geometry_sha256": "g",
            "input_sha256": "i",
            "output_sha256": job.key,
            "checks": {},
        }

    monkeypatch.setattr(worker, "preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "measure_case", measure)
    monkeypatch.setattr(worker, "controls_run", lambda options: {"controls": controls})
    monkeypatch.setattr(
        worker,
        "adapter_results",
        lambda name, geom, jobs, *args, **kwargs: (
            (job, None, None, None) for job in jobs
        ),
    )
    monkeypatch.setattr(
        processes,
        "worker",
        lambda mode, config, *args, **kwargs: worker.execute(config, Timing()),
    )

    def run_pass(binaries=tmp_path):
        return processes.timings(
            tmp_path,
            tmp_path,
            entries,
            binaries,
            1,
            gpu=None,
            anchor=None if recording_pass else {"copy": {"median_ms": 1.0}},
            checkpoints=tmp_path / "passes",
            budget_root=tmp_path,
            recording=recording_pass,
        )

    with pytest.raises(KeyboardInterrupt):
        run_pass()
    controls["copy"]["samples_ms"] = [1.03]
    assert run_pass()[1]
    assert calls == ["one", "two"]
    controls["copy"]["samples_ms"] = [1.005]
    runs, issues = run_pass()
    assert not issues and runs[0]["controls"]["copy"]["samples_ms"] == [1.0]
    assert calls == ["one", "two", "two"]
    controls["copy"]["samples_ms"] = [1.1]
    assert run_pass(tmp_path / "same-binaries") == (runs, [])
    folder = tmp_path / "passes" / "0"
    (folder / "two").write_bytes((folder / "one").read_bytes())
    with pytest.raises(ValueError, match="corrupt"):
        run_pass()


def test_new_morton_experiment_checks_current_original(monkeypatch):
    from dataclasses import asdict

    import numpy as np

    from benchmarks import changed_worker as worker
    from benchmarks.cases import Case
    from benchmarks.execution import TIMING_SCOPES, Job, Timing

    case = Case("closest_point", "bunny", "small", order="morton")
    config = {
        "cases": {"new": {"case": asdict(case), "generator": "v"}},
        "recording": False,
        "expected_inputs": {},
        "references": {},
        "refresh_references": {},
        "baseline_cases": {},
    }
    checked = []
    monkeypatch.setattr(
        worker.runner,
        "reproduce",
        lambda name, geom, job, *args: checked.append(job.case.order),
    )
    monkeypatch.setattr(
        worker.runner, "check_answers", lambda *args, **kwargs: ("unchecked", {}, "")
    )
    row = worker.measure_case(
        config,
        None,
        "mesh",
        Job(case, {}, "new"),
        Timing(repeats=1),
        {"status": np.array([1])},
        [1.0],
        {
            "device": "cuda:0",
            "launches": 1,
            "index_sha256": "packed",
            "timing_scope": TIMING_SCOPES["morton"],
        },
        {},
        {},
    )
    assert checked == ["original"]
    assert row["validation"] == "unverified change"
    recording.verify_orders(
        config["cases"],
        {"new": row["output_sha256"], "new-original": row["original_sha256"]},
    )


@pytest.mark.parametrize("preflight_drift", [False, True])
def test_full_resume_is_independent_of_drift_route(
    tmp_path, monkeypatch, preflight_drift
):
    from dataclasses import asdict

    from benchmarks.cases import Case

    plan = {
        "one": {
            "case": asdict(Case("aabb_overlap", "points3", "2")),
            "primitive": "points3",
            "references": [],
        }
    }
    env = {"cuda_toolkit": [13, 4]}
    previous = {"commit": "old", "controls": {"copy": {"median_ms": 1.0}}, "cases": {}}
    calls = []

    def worker(mode, *args, **kwargs):
        calls.append(mode)
        if mode == "codegen":
            return {
                "plan": plan,
                "kernels": {},
                "hardware": env,
                "arithmetic": "fp32",
                "wall_seconds": 0,
            }
        if mode == "fixtures":
            return {
                "cases": {"one": {"geometry_sha256": "geometry"}},
                "wall_seconds": 0,
            }
        assert mode == "controls"
        return {
            "runs": [
                {"controls": {"copy": {"samples_ms": [2 if preflight_drift else 1]}}}
            ],
            "wall_seconds": 0,
        }

    def timings(*args, checkpoints, anchor, expected_inputs=None, **kwargs):
        if anchor:
            assert expected_inputs
            return [], [{"control": "copy"}]
        assert not expected_inputs
        checkpoints.mkdir(parents=True, exist_ok=True)
        calls.append(checkpoints)
        raise KeyboardInterrupt

    monkeypatch.setattr(recording, "_worktree", lambda commit: tmp_path)
    monkeypatch.setattr(recording, "tree_hash", lambda *args: "tree")
    monkeypatch.setattr(recording, "_previous_baseline", lambda *args: previous)
    monkeypatch.setattr(discovery, "case_scope", lambda *args: (plan.copy(), set()))
    monkeypatch.setattr(processes, "worker", worker)
    monkeypatch.setattr(processes, "timings", timings)
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            recording.record(
                tmp_path,
                "main",
                {"gpu": env},
                tmp_path,
                tmp_path,
                gpu=None,
                prepare_gpu=None,
                stored=False,
                arithmetic="fp32",
            )
        preflight_drift = not preflight_drift
    assert calls.count("controls") == 1
    assert calls[-1] == calls[-2] and calls[-1].name.startswith("full-")


def test_gpu_selection_follows_cuda_visibility_and_uuid_locks(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "work_root", lambda: tmp_path)
    monkeypatch.setattr(
        gpu.subprocess, "check_output", lambda *a, **kw: '[["GPU-C","GPU-B"],[13,4]]'
    )
    busy = {"GPU-C"}

    def smi(query, uuid=None):
        if uuid is None:
            return "\n".join(
                f"{i}, GPU-{letter}, Example, 123, 8.6"
                for i, letter in enumerate("ABC")
            )
        if "pid" in query:
            return "999999" if uuid in busy else ""
        return "0"

    monkeypatch.setattr(gpu, "_smi", smi)
    with pytest.raises(ValueError, match="visibility"), gpu.reserve_gpu("0"):
        pytest.fail("hidden GPU selected")
    with pytest.raises(ValueError, match="busy"), gpu.reserve_gpu("GPU-C"):
        pytest.fail("busy GPU selected")
    with gpu.reserve_gpu(None) as first:
        assert first.uuid == "GPU-B" and first.index == "1"
        with pytest.raises(ValueError, match="locked"), gpu.reserve_gpu("1"):
            pytest.fail("same GPU selected twice")
        busy.clear()
        with gpu.reserve_gpu(None) as second:
            assert second.uuid == "GPU-C"
    with gpu.reserve_gpu("GPU-B") as again:
        assert again.hardware == first.hardware


def test_workers_pin_the_reserved_device_and_require_compatible_codegen(
    tmp_path, monkeypatch
):
    import json

    info = {
        "uuid": "GPU-T",
        "name": "timing",
        "compute_cap": "8.6",
        "driver_version": "123",
        "cuda_toolkit": [13, 4],
    }
    prep = info | {"uuid": "GPU-P"}
    monkeypatch.setattr(gpu, "work_root", lambda: tmp_path)
    monkeypatch.setattr(gpu, "visible_gpus", lambda: [("5", info), ("4", prep)])
    monkeypatch.setattr(gpu, "_idle", lambda uuid: True)
    launched = []

    def launch(command, *, env, pass_fds, **kwargs):
        uuid = env["CUDA_VISIBLE_DEVICES"]
        assert json.loads(Path(command[-2]).read_text())["gpu_uuid"] == uuid
        assert len(pass_fds) == 1
        launched.append((command[-3], uuid))
        Path(command[-1]).write_text("{}")

    monkeypatch.setattr(processes.subprocess, "run", launch)
    with gpu.reserve_gpu("5") as timing:
        processes.codegen({}, tmp_path, tmp_path, timing, None)
        processes.codegen({}, tmp_path, tmp_path, timing, "4")
        processes.worker("controls", {}, tmp_path, tmp_path, gpu=timing)
        processes.worker("timing", {}, tmp_path, tmp_path, gpu=timing)
        prep["compute_cap"] = "9.0"
        with pytest.raises(ValueError, match="incompatible"):
            processes.codegen({}, tmp_path, tmp_path, timing, "4")
    assert launched == [
        ("codegen", "GPU-T"),
        ("codegen", "GPU-P"),
        ("controls", "GPU-T"),
        ("timing", "GPU-T"),
    ]


def test_selected_device_checks_warp_and_restores_visibility(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,2")
    monkeypatch.setattr(gpu, "work_root", lambda: tmp_path)
    info = {"uuid": "GPU-B", "name": "B"}
    monkeypatch.setattr(gpu, "visible_gpus", lambda: [("2", info)])
    monkeypatch.setattr(gpu, "_idle", lambda uuid: True)
    devices = [SimpleNamespace(uuid="GPU-A")]
    monkeypatch.setattr(wp, "get_cuda_devices", lambda: devices)
    with pytest.raises(ValueError, match="Warp sees"), gpu.selected_device("2"):
        pytest.fail("worker used the wrong GPU")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,2"
    devices[0].uuid = "GPU-B"
    pids = {"99999"}
    monkeypatch.setattr(gpu, "_compute_pids", lambda uuid: pids)
    with pytest.raises(ValueError, match="another compute"), gpu.selected_device("2"):
        pytest.fail("a competing process started during preparation")
    pids.clear()
    with gpu.selected_device("GPU-B") as hardware:
        assert hardware == info and os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-B"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,2"


def test_reference_groups_match_order_and_launch_tier(monkeypatch):
    from dataclasses import replace

    import numpy as np

    from benchmarks import changed_worker as worker
    from benchmarks.cases import Case
    from benchmarks.execution import TIMING_SCOPES, Job, Timing

    case = Case("aabb_overlap", "bunny", "small", batch_size=1)
    jobs = [
        Job(case, {}, "a"),
        Job(replace(case, order="morton"), {}, "b"),
        Job(case, {}, "c"),
        Job(case, {}, "d"),
    ]
    outputs = {"value": np.zeros(1, np.int32)}
    tiers = {"a": 32, "b": 32, "c": 4, "d": 32}
    calls = []

    def measure(name, geometry, batch, options, *, prepared):
        calls.append((name, tuple(job.key for job in batch), options.launches))
        assert options.graph_warmup_ms == 0
        for job in batch:
            yield job, outputs, [1.0] * options.repeats, {
                "device": options.device,
                "timing_scope": TIMING_SCOPES[job.case.order],
                "launches": options.launches,
            }

    monkeypatch.setattr(worker.runner, "adapter_results", measure)
    monkeypatch.setattr(worker, "compare", lambda *args: {"status": "pass"})
    config = {"refresh_references": dict.fromkeys(tiers, ("warp",))}
    stream = ((job, outputs, [], {"launches": tiers[job.key]}) for job in jobs)
    collected = list(worker.collect_group(config, None, tiers, stream, Timing(), {}))
    assert calls == [
        ("warp", ("a", "d"), 32),
        ("warp", ("b",), 32),
        ("warp", ("c",), 4),
    ]
    assert [item[0].key for item, _, _ in collected] == list(tiers)
    assert all(refs["warp"]["metadata"]["launches"] == tiers[item[0].key]
               and checks["warp"]["status"] == "pass" for item, refs, checks in collected)
    with pytest.raises(ValueError, match="missing or out-of-order"):
        list(worker.collect_group(config, None, tiers, iter(()), Timing(), {}))


def test_warmup_is_paid_by_controls_only(monkeypatch):
    from benchmarks import controls
    from benchmarks.execution import Timing, comparable

    seen = []
    monkeypatch.setattr(controls.wp, "get_device", lambda _: None)
    monkeypatch.setattr(controls.wp, "full", lambda *a, **kw: (1,))
    monkeypatch.setattr(controls.wp, "empty_like", lambda source: None)

    def capture(launch, options, **kwargs):
        seen.append(options.graph_warmup_ms)
        return (), [1.0], {"launches": options.launches, "sm_clock_mhz": [1000, 1000]}

    monkeypatch.setattr(controls, "measure", capture)
    options = Timing(repeats=5, warmups=3)
    controls.measure_controls(options)
    assert seen == [300, 300]
    assert options.graph_warmup_ms == 0
    metadata = dict(vars(options), instrumentation="CUDA graph events", timing_scope="resident kernel")
    assert comparable(metadata, metadata)
    assert not comparable(metadata, dict(metadata, graph_warmup_ms=300))


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires a CUDA GPU")
def test_gpu_worker_groups_and_resumes_both_orders(tmp_path, monkeypatch):
    from dataclasses import asdict, replace

    from benchmarks import changed_worker as worker
    from benchmarks.cases import Case
    from benchmarks.execution import Timing, comparable

    entries = {}
    for query in ("radius_any", "aabb_overlap"):
        case = Case(query, "bunny", "small", batch_size=1024, workload="near_surface")
        for order in ("original", "morton"):
            cid = query if order == "morton" else query + "-original"
            entries[cid] = {"case": asdict(replace(case, order=order)), "generator": "test"}
    config = {
        "cases": entries,
        "recording": True,
        "references": {},
        "refresh_references": {cid: ["warp"] for cid in entries},
        "baseline_cases": {},
        "expected_inputs": {},
        "control_anchor": None,
        "warm_retry": False,
        "checkpoint": str(tmp_path / "pass"),
        "budget_root": str(tmp_path),
        "launches": {},
        "builds": {},
    }
    options = Timing(repeats=5, warmups=3)
    with gpu.selected_device(None):
        result = worker.execute(config, options)
        assert not result["drift"] and result["cases"].keys() == entries.keys()
        recording.verify_orders(
            entries, {cid: row["output_sha256"] for cid, row in result["cases"].items()}
        )
        for row in result["cases"].values():
            assert row["validation"] == "reference validated"
            assert comparable(row["metadata"], row["references"]["warp"]["metadata"])
        monkeypatch.setattr(worker, "controls_run", lambda *_: pytest.fail("remeasured"))
        assert worker.execute(config, options) == result
