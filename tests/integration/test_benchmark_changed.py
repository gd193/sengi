import sys
from pathlib import Path
from shutil import which
from subprocess import run

import pytest
import warp as wp

from benchmarks import changed, ledger


def test_regression_requires_three_independent_medians():
    base = {"median_ms": 1.0, "mad_ms": 0.05}
    assert changed._verdict(base, {"run_medians_ms": [1.01]}) == "inconclusive"
    assert changed._verdict(base, {"run_medians_ms": [1.2]}) == "directionally slower"
    assert changed._verdict(base, {"run_medians_ms": [0.8]}) == "directionally faster"
    assert changed._verdict(base, {"run_medians_ms": [1.2, 1.2]}) == "same"
    assert changed._verdict(base, {"run_medians_ms": [1.2, 1.2, 1.07]}) == "same"
    assert changed._verdict(base, {"run_medians_ms": [1.2, 1.2, 1.2]}) == "regression"
    assert changed._verdict(base, {"run_medians_ms": [0.8, 0.8, 0.8]}) == "faster"


def _write(root, name, content=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _git(root, *args):
    run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=root, check=True, capture_output=True,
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
.version 7.5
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
        "cases": {cid: {"geometry_sha256": "same", "input_sha256": "same", "index_sha256": "same"} for cid in ("same", "inputs", "index", "kernel")},
        "codegen": {
            "cases": {"same": "original", "inputs": "original", "index": "original", "kernel": "original"},
            "kernels": {"original": ["original instructions"]},
        },
    }
    candidate = {
        "cases": {"same": "renamed", "inputs": "renamed", "index": "renamed", "kernel": "changed", "new": "renamed"},
        "kernels": {"renamed": ["original instructions"], "changed": ["new instructions"]},
        "plan": dict.fromkeys(("same", "inputs", "index", "kernel", "new"), {}),
    }
    inputs = {cid: {"geometry_sha256": "same", "input_sha256": "same", "index_sha256": "same"} for cid in candidate["plan"]}
    inputs["inputs"]["input_sha256"] = "changed"
    inputs["index"]["index_sha256"] = "changed"
    retime, same_inputs = changed._case_scope(previous, candidate, inputs)
    assert retime.keys() == {"inputs", "index", "kernel", "new"}
    assert same_inputs == {"same", "index", "kernel"}


def test_incremental_requires_positive_reference_identity():
    old = {"identity": "same", "median_ms": 1.0, "outputs": "hash"}
    unattested = {"median_ms": 1.0, "outputs": "hash"}
    previous = {"cases": {"case": {"references": {"cubql": old, "fcpw": old, "warp": unattested}}}}
    plan = {"case": {"primitive": "triangles", "references": ["cubql", "fcpw", "warp"]}}
    identities = {("cubql", "triangles"): "same", ("fcpw", "triangles"): "new", ("warp", "triangles"): "new"}
    refresh, inherited = changed._reference_scope(plan, previous, {"case"}, identities)
    assert refresh == {"case": ["fcpw", "warp"]}
    assert inherited == {"case": {"cubql": old}}
    refresh, inherited = changed._reference_scope(plan, previous, set(), identities)
    assert refresh == {"case": ["cubql", "fcpw", "warp"]}
    assert inherited == {}


def test_carried_output_survives_removal_of_the_source_baseline(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    original = source / "arrays" / "hash.npz"
    _write(source, "arrays/hash.npz", "output")
    row = changed._copy_measurement({"outputs": "hash", "source_baseline": "origin"}, source, target, True)
    original.unlink()
    assert row["source_baseline"] == "origin"
    assert (target / "arrays" / "hash.npz").read_text() == "output"


def test_timing_workers_freeze_probe_tier_and_reject_drift(monkeypatch, tmp_path):
    requests = []

    def worker(mode, request, source, staging, gpu, *, lock_fd):
        requests.append(request["launches"].copy())
        if len(requests) == 1:
            return {"cases": {"case": {"metadata": {"launches": 32}}},
                    "drift": [], "reference_errors": {}}
        return {"cases": {}, "drift": [{"control": "memory_copy", "change_pct": 5.0}]}

    monkeypatch.setattr(changed, "_worker", worker)
    results, issues = changed._timings(
        tmp_path, tmp_path, {"case": {}}, tmp_path, 3,
        lock_fd=None, anchor={"memory_copy": {"median_ms": 1.0}},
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


def test_changed_rejects_scope_from_other_arithmetic(tmp_path):
    from types import SimpleNamespace
    from benchmarks.results import file_hash, write_json

    state = tmp_path / "tree" / "env" / "changed" / "base" / "manifest"
    state.mkdir(parents=True)
    hardware = {"cuda_toolkit": [13, 4]}
    candidate = {"hardware": hardware, "cases": {}, "kernels": {}, "plan": {}}
    write_json(state / "codegen-cfp32.json", candidate | {"arithmetic": "cfp32"})
    snapshot = tmp_path / "fp32-scope.json"
    write_json(snapshot, candidate | {"arithmetic": "fp32"})
    args = SimpleNamespace(arithmetic="cfp32", force_drift=False, scope_from=snapshot, codegen_only=False)
    base = {"commit": "base", "codegen": candidate}
    with pytest.raises(ValueError, match="scope snapshot.*arithmetic"):
        changed._compare(args, base, tmp_path, {}, None, tmp_path, 0., state, "runs-3-cfp32", file_hash(snapshot))


@pytest.mark.parametrize("layout_change", [False, True])
def test_focused_experiment_queues_despite_rough_estimate(tmp_path, monkeypatch, capsys, layout_change):
    from types import SimpleNamespace
    state = tmp_path / "tree" / "env" / "changed" / "base" / "manifest"
    hardware = {"cuda_toolkit": [13, 4]}
    candidate = {"hardware": hardware, "cases": {"a": "k", "b": "k"},
                 "kernels": {"k": []}, "plan": {"a": {"case": "first"}, "b": {"case": "second"}}}
    baseline = candidate | {"cases": {}, "kernels": {}}
    base = {"commit": "base", "codegen": baseline, "cases": {}, "wall_seconds": {},
            "retimed_cases": 1, "timing_wall_seconds": 903}
    args = SimpleNamespace(experiment="b", arithmetic="fp32", force_drift=False)
    candidate.update(cases={"b": "k"}, plan={"b": candidate["plan"]["b"]}, inspection_seconds=1)
    args.codegen_only = False
    base.update(controls={}, array_directory="arrays")

    if layout_change:
        base["codegen"] = candidate
        fixture = {"geometry_sha256": "geometry", "input_sha256": "inputs", "index_sha256": "aligned"}
        base["cases"]["b"] = fixture | {"index_sha256": "original", "median_ms": 1, "launches": 1,
                                       "references": {}}

        def fixtures(mode, config, *args, **kwargs):
            assert mode == "fixtures" and set(config["cases"]) == {"b"}
            return {"cases": {"b": fixture}}

        monkeypatch.setattr(changed, "_worker", fixtures)

    class Queued(Exception):
        pass

    def queue():
        raise Queued

    monkeypatch.setattr(changed, "timing_queue", queue)
    with pytest.raises(Queued):
        changed._compare(args, base, tmp_path, {}, None, tmp_path, 0., state,
                         "experiment", None, focused=candidate)
    output = capsys.readouterr().out
    assert "Experiment b second" in output and "301.0 s" in output and "first" not in output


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
    from contextlib import nullcontext

    from benchmarks import cli
    from benchmarks.results import write_json

    monkeypatch.setattr(changed, "work_root", lambda: tmp_path)
    monkeypatch.setattr(changed, "_worktree", lambda commit: changed.ROOT)
    monkeypatch.setattr(changed, "git", lambda *args: "" if args[0] == "rev-list" else "main-commit")
    monkeypatch.setattr(changed, "environment", lambda: {gpu: {"compute_cap": 86} for gpu in ("gpu0", "gpu1")})
    monkeypatch.setattr(changed, "tree_hash", lambda *args: "tree")
    monkeypatch.setattr(changed, "timing_queue", lambda: nullcontext(None))
    monkeypatch.setattr(changed, "record_path", lambda **kwargs: tmp_path / "tree" / "env")
    hardware = {"cuda_toolkit": list(wp.get_cuda_toolkit_version())}
    worker_modes = []

    def worker(mode, config, *args, **kwargs):
        worker_modes.append((mode, config["arithmetic"]))
        if mode == "codegen":
            return {"arithmetic": config["arithmetic"], "hardware": hardware, "wall_seconds": 0,
                    "plan": {}, "kernels": {}, "cases": {}}
        pytest.fail(f"unexpected worker {mode}")

    def timings(*args, arithmetic, **kwargs):
        worker_modes.append(("timing", arithmetic))
        return [{"controls": {"control": {"samples_ms": [1]}}, "wall_seconds": 0}], []

    monkeypatch.setattr(changed, "_worker", worker)
    monkeypatch.setattr(changed, "_timings", timings)
    for mode in ("fp32", "cfp32"):
        assert cli.main(["changed", "--record-baseline", "--arithmetic", mode]) == 0
        assert cli.main(["changed", "--acceptance", "--arithmetic", mode]) == 0
    assert worker_modes == [(phase, mode) for mode in ("fp32", "cfp32")
                            for phase in ("codegen", "timing", "codegen")]
    root = tmp_path / "sengi-baselines"
    fp32 = json.loads((root / "main-commit" / "baseline.json").read_text())
    manifest = root / "cfp32" / "main-commit" / "baseline.json"
    assert fp32["codegen"]["arithmetic"] == "fp32"
    assert json.loads(manifest.read_text())["codegen"]["arithmetic"] == "cfp32"
    write_json(manifest, fp32)
    with pytest.raises(SystemExit) as result:
        cli.main(["changed", "--acceptance", "--arithmetic", "cfp32"])
    assert result.value.code == 2
