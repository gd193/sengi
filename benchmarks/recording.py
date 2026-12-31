"""Incremental, bounded main recordings and their dependency identities."""

import fcntl
import json
import shutil
from statistics import median

from benchmarks import discovery, processes, regression
from benchmarks.cases import Case
from benchmarks.execution import (
    INDEX_KEYS,
    INVALID_OUTPUTS,
    control_drift,
)
from benchmarks.gpu import (
    cache_root,
    timing_queue,
)
from benchmarks.ledger import ROOT, TOOL_ROOT, git, tree_hash
from benchmarks.planner import fixture_key
from benchmarks.regression import RUNS_REQUIRED
from benchmarks.results import (
    VALIDATION_SOURCES,
    digest,
    file_hash,
)
from benchmarks.storage import (
    BASELINE_LIMIT,
    budget,
    preflight,
    read_record,
    save_record,
)

SCHEMA = 7


def _worktree(commit):
    expected_tree = git("rev-parse", f"{commit}^{{tree}}")
    if git("rev-parse", "HEAD") == commit and tree_hash() == expected_tree:
        return ROOT
    path = cache_root() / "worktrees" / commit
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            git("worktree", "add", "--detach", str(path), commit)
        if (
            git("rev-parse", "HEAD", root=path) != commit
            or tree_hash(path) != expected_tree
        ):
            raise ValueError(f"baseline worktree must be clean at {commit}: {path}")
    return path


def _control_medians(run):
    return {key: median(row["samples_ms"]) for key, row in run["controls"].items()}


def control_launches():
    from benchmarks.controls import CONTROL_LAUNCHES

    return CONTROL_LAUNCHES


def _previous_baseline(path, commit, env, arithmetic):
    ancestors = git("rev-list", "--first-parent", commit).splitlines()[1:]
    for ancestor in ancestors:
        manifest = path.parent / ancestor / "baseline.json"
        if manifest.is_file():
            if json.loads(manifest.read_text()).get("schema") != SCHEMA:
                continue
            previous = read_record(manifest)
            if (
                previous["schema"] == SCHEMA
                and previous["commit"] == ancestor
                and previous["codegen"].get("arithmetic") == arithmetic
                and previous["environment"] == env
                and previous.get("control_launches") == control_launches()
            ):
                return previous
    return None


def _controls_summary(runs):
    medians = [_control_medians(run) for run in runs]
    return {
        name: regression.milliseconds([{"median_ms": run[name]} for run in medians])
        for name in medians[0]
    }


def validation_identity():
    return digest(
        [
            file_hash(TOOL_ROOT / "benchmarks" / name)
            for name in (*VALIDATION_SOURCES, "changed_worker.py")
        ]
    )


def build_plan(plan):
    return {
        digest(fixture_key(Case(**entry["case"]))): entry for entry in plan.values()
    }


def preflight_storage(path, plan):
    preflight(path, (Case(**entry["case"]) for entry in plan.values()), BASELINE_LIMIT)


def verify_orders(plan, outputs, base=None):
    for cid, entry in plan.items():
        if entry["case"]["order"] != "morton":
            continue
        guard = cid + "-original"
        expected = outputs.get(guard)
        if expected is None and base and guard in base["cases"]:
            expected = next(iter(base["cases"][guard]["checks_by_digest"]))
        if expected is None or outputs[cid] != expected:
            raise ValueError(f"Morton restoration differs from original for {cid}")


def record(path, commit, env, binaries, staging, *, stored, arithmetic):
    source = _worktree(commit)
    suite = TOOL_ROOT
    tool_tree = tree_hash(suite)
    build_record = binaries / "build.json"
    checkpoint_key = digest(
        [
            commit,
            env,
            arithmetic,
            tool_tree,
            str(binaries),
            file_hash(build_record) if build_record.is_file() else None,
            file_hash(path / "baseline.json") if stored else None,
        ]
    )
    checkpoints = path / "recording" / checkpoint_key
    config = {"binaries": str(binaries), "arithmetic": arithmetic}
    codegen_file = checkpoints / "codegen.json"
    if codegen_file.is_file():
        codegen = read_record(codegen_file)
        print(f"Reusing codegen for {len(codegen['kernels'])} kernels", flush=True)
    else:
        codegen = processes.worker(
            "codegen", config | {"preload_references": True}, source, staging, gpu=1
        )
        save_record(codegen_file, codegen)
        print(
            f"Bound {len(codegen['kernels'])} kernels in {codegen['wall_seconds']:.2f} s",
            flush=True,
        )
    if codegen.get("arithmetic") != arithmetic:
        raise ValueError(f"baseline codegen must declare {arithmetic} arithmetic")
    if codegen["hardware"]["cuda_toolkit"] != env["cuda_toolkit"]:
        raise ValueError("GPU 1 codegen used a different CUDA toolkit")
    plan = codegen["plan"]
    preflight_storage(path, plan)
    identities = discovery.reference_identities(plan, binaries, suite)
    if any(value is None for value in identities.values()):
        missing = [
            f"{name}/{primitive}"
            for (name, primitive), value in identities.items()
            if not value
        ]
        raise ValueError(f"baseline requires the planned reference binaries: {missing}")
    builds = build_plan(plan)
    validation_key = validation_identity()
    full = checkpoints / (
        "full-" + digest(sorted((list(pair), key) for pair, key in identities.items()))
    )
    # Once a full recording starts, resume it even if preflight would now
    # admit an incremental run. Only incremental runs inherit fixture hashes.
    previous = (
        None
        if stored or full.exists()
        else _previous_baseline(path, commit, env, arithmetic)
    )
    preflight, drift_attempts = [], []
    phases = {"codegen": codegen["wall_seconds"]}
    with timing_queue() as lock_fd:
        if previous:
            check = processes.worker(
                "controls",
                config | {"runs": RUNS_REQUIRED},
                source,
                staging,
                gpu=0,
                lock_fd=lock_fd,
            )
            preflight = check["runs"]
            phases["control check"] = check["wall_seconds"]
            issues = [
                dict(issue, run=index)
                for index, run in enumerate(preflight, 1)
                for issue in control_drift(run["controls"], previous["controls"])
            ]
            if issues:
                drift_attempts.append({"controls": preflight, "drift": issues})
                previous = None
                print(
                    f"Preflight control drift {issues}. Recording all Sengi and reference measurements.",
                    flush=True,
                )

        runs = []
        if previous:
            checked = processes.worker(
                "fixtures", config | {"cases": plan}, source, staging, gpu=1
            )
            expected_inputs = checked["cases"]
            phases["fixture identities"] = checked["wall_seconds"]
            sengi_cases, same_inputs = discovery.case_scope(
                previous, codegen, expected_inputs
            )
            refresh, inherited = discovery.reference_scope(
                plan, previous, same_inputs, identities
            )
            # Each newly timed reference needs validation against every admitted Sengi
            # digest. Re-time Sengi so every measured answer can be checked.
            sengi_cases.update({cid: plan[cid] for cid in refresh})
            if previous.get("validation_identity") != validation_key:
                sengi_cases = plan
            launches = {
                cid: row["launches"]
                for cid, row in previous["cases"].items()
                if cid in same_inputs
            }
            for cid in same_inputs:
                expected_inputs[cid]["input_sha256"] = previous["cases"][cid][
                    "input_sha256"
                ]
            print(
                f"Incremental scope {len(sengi_cases)} Sengi cases; "
                f"{sum(map(len, refresh.values()))} reference measurements",
                flush=True,
            )
            for attempt in range(2):
                run_key = digest(
                    [
                        previous["commit"],
                        previous["controls"],
                        sorted(sengi_cases),
                        refresh,
                        sorted((list(pair), key) for pair, key in identities.items()),
                        expected_inputs,
                    ]
                )
                recording = checkpoints / f"incremental-{run_key}-{attempt}"
                runs, issues = processes.timings(
                    source,
                    staging,
                    sengi_cases,
                    binaries,
                    RUNS_REQUIRED,
                    lock_fd=lock_fd,
                    anchor=previous["controls"],
                    checkpoints=recording,
                    budget_root=path,
                    recording=True,
                    arithmetic=arithmetic,
                    launches=launches,
                    builds=builds,
                    references=inherited,
                    refresh=refresh,
                    expected_inputs=expected_inputs,
                    warm_retry=bool(attempt),
                )
                if not issues:
                    break
                drift_attempts.append(
                    {"controls": [run["controls"] for run in runs], "drift": issues}
                )
                shutil.rmtree(recording, ignore_errors=True)
                print(
                    f"Timing worker control drift {issues}. "
                    + (
                        "Recording all Sengi and reference measurements."
                        if attempt
                        else "Retrying after GPU warm-up."
                    ),
                    flush=True,
                )
            if issues:
                previous = None
        if not previous:
            sengi_cases = plan
            refresh = {
                cid: entry["references"]
                for cid, entry in plan.items()
                if entry["references"]
            }
            inherited = {}
            print(
                f"Full scope {len(sengi_cases)} Sengi cases; "
                f"{sum(map(len, refresh.values()))} reference measurements",
                flush=True,
            )
            runs, issues = processes.timings(
                source,
                staging,
                sengi_cases,
                binaries,
                RUNS_REQUIRED,
                lock_fd=lock_fd,
                anchor=None,
                checkpoints=full,
                budget_root=path,
                recording=True,
                arithmetic=arithmetic,
                refresh=refresh,
                builds=builds,
            )
            if issues:
                raise ValueError(
                    f"resumed baseline controls drifted, retry when stable: {issues}"
                )

    phases["timing"] = sum(run["wall_seconds"] for run in runs)
    table = {}
    for cid, entry in plan.items():
        fresh_refs = {}
        if cid in sengi_cases:
            rows = [run["cases"][cid] for run in runs]
            first = rows[0]
            for row in rows:
                if row["validation"] in INVALID_OUTPUTS or any(
                    row[key] != first[key] for key in INDEX_KEYS
                ):
                    raise ValueError(
                        f"invalid or changed prepared fixture across baseline runs for {cid}"
                    )
                if row["output_sha256"] != first["output_sha256"]:
                    raise ValueError(f"non-reproducible baseline output for {cid}")
            table[cid] = {
                **regression.milliseconds(rows),
                "samples_ms": [row["samples_ms"] for row in rows],
                "order": entry["case"]["order"],
                "generator": first["generator"],
                **{key: first[key] for key in INDEX_KEYS},
                "checks_by_digest": {first["output_sha256"]: first["checks"]},
                "disputed_references": sorted(
                    name
                    for name, check in first["checks"].items()
                    if check["status"] in ("mismatch", "xfail")
                ),
                "sm_clock_mhz": [row["metadata"]["sm_clock_mhz"] for row in rows],
                "launches": first["metadata"]["launches"],
            }
            fresh_refs = {
                name: dict(
                    ref, identity=discovery.reference_identity(name, entry, identities)
                )
                for name, ref in first["references"].items()
            }
        else:
            table[cid] = previous["cases"][cid].copy()
            table[cid].setdefault("source_baseline", previous["commit"])
        table[cid]["references"] = fresh_refs | inherited.get(cid, {})
    verify_orders(
        plan, {cid: next(iter(row["checks_by_digest"])) for cid, row in table.items()}
    )
    for cid, entry in plan.items():
        if entry["case"]["order"] != "morton":
            continue
        original = table[cid + "-original"]["references"]
        for name, ref in table[cid]["references"].items():
            if ref.get("output_sha256") != original[name].get("output_sha256"):
                raise ValueError(f"{name} Morton restoration differs for {cid}")
    build_table = {}
    for key in builds:
        values = [run["builds"][key] for run in runs]
        build_table[key] = dict(
            regression.milliseconds(values),
            fixture=values[0]["fixture"],
            geometry_sha256=values[0]["geometry_sha256"],
        )
    controls = previous["controls"] if previous else _controls_summary(runs)
    missing = sum(
        ref.get("status") == "missing"
        for row in table.values()
        for ref in row["references"].values()
    )
    disputed = sum(len(row["disputed_references"]) for row in table.values())
    if (
        tree_hash(suite) != tool_tree
        or discovery.reference_identities(plan, binaries, suite) != identities
    ):
        raise ValueError(
            "benchmark source or reference identities changed during recording"
        )
    manifest = {
        "tool_tree": tool_tree,
        "builds": build_table,
        "binaries": str(binaries),
        "schema": SCHEMA,
        "commit": commit,
        "environment": env,
        "codegen": codegen,
        "cases": table,
        "controls": controls,
        "control_runs": [run["controls"] for run in runs],
        "control_launches": control_launches(),
        "control_check": preflight,
        "drift_attempts": drift_attempts,
        "timing_wall_seconds": phases["timing"],
        "wall_seconds": phases,
        "validation_identity": validation_key,
        "disputed_comparisons": disputed,
        "missing_references": missing,
        "previous_baseline": previous["commit"] if previous else None,
        "retimed_cases": len(sengi_cases),
        "retimed_references": sum(map(len, refresh.values())),
    }
    with budget(path, BASELINE_LIMIT):
        save_record(path / "baseline.json", manifest)
    shutil.rmtree(checkpoints)
    print(
        "Baseline phases "
        + ", ".join(f"{key} {seconds:.2f} s" for key, seconds in phases.items())
    )
    print(
        f"Recorded {len(table)} cases, {disputed} disputed comparisons, {missing} missing reference measurements, {(path / 'baseline.json').stat().st_size:,} manifest bytes at {path}"
    )
    return missing
