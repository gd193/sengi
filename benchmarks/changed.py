"""Record a main baseline and gate only cases whose Sengi cubins changed."""

import csv
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic

from benchmarks.codegen import STATS, cuobjdump
from benchmarks.execution import launches_for
from benchmarks.gpu import LAB, cache_defaults, gpu_environment, timing_queue
from benchmarks.ledger import ROOT, TOOL_ROOT, environment, git, record_path, tree_hash
from benchmarks.results import atomic_file, digest, file_hash, write_json

SCHEMA = 1
RUNS_REQUIRED = 3
MAX_ARRAY_BYTES = 20_000_000_000
BAD_OUTPUTS = {"mismatch", "failed", "fixture changed", "unverified change"}


def _worker(mode, config, source, staging, gpu, *, lock_fd=None):
    request = staging / "request.json"
    output = staging / "response.json"
    write_json(request, config)
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": gpu_environment(gpu)["uuid"],
        "PYTHONPATH": os.pathsep.join((str(source / "src"), str(TOOL_ROOT))),
        "PYTHONSAFEPATH": "1",
        "PYTHONUNBUFFERED": "1",
    }
    start = monotonic()
    subprocess.run(
        [sys.executable, "-m", "benchmarks.changed_worker", mode, str(request), str(output)],
        cwd=source, env=env, check=True,
        pass_fds=(lock_fd,) if lock_fd is not None else (),
    )
    result = json.loads(output.read_text())
    result["wall_seconds"] = monotonic() - start
    return result


def _worktree(commit):
    if git("rev-parse", "HEAD") == commit and not git("status", "--porcelain"):
        return ROOT
    path = LAB / "sengi-cache" / "worktrees" / commit
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            git("worktree", "add", "--detach", str(path), commit)
        if git("rev-parse", "HEAD", root=path) != commit or git("status", "--porcelain", root=path):
            raise ValueError(f"baseline worktree must be clean at {commit}: {path}")
    return path


def _milliseconds(rows):
    medians = [row["median_ms"] for row in rows]
    center = median(medians)
    return {
        "median_ms": center,
        "mad_ms": median(abs(value - center) for value in medians),
        "run_medians_ms": medians,
    }


def _control_medians(run):
    return {key: median(row["samples_ms"]) for key, row in run["controls"].items()}


def _launch_counts(cases):
    return {cid: launches_for(row["median_ms"]) for cid, row in cases.items()}


def _array_geometry_scope(cases):
    from benchmarks.cases import CATALOG

    def bytes_for(entry):
        case = entry["case"]
        params = case["parameters"]
        if case["query"] == "knn":
            width = params.get("k", 4)
        elif case["query"] == "all_hits":
            width = params.get("max_hits", 4 if case["workload"] == "builtin" else 16)
        else:
            width = 1
        components = {"point": 3, "normal": 3, "distance": width, "id": width}
        return (1 + len(entry["references"])) * sum(
            case["batch_size"] * components.get(field, 1) * 8 + 512
            for field in CATALOG[case["query"]].outputs
        )

    if sum(map(bytes_for, cases.values())) <= MAX_ARRAY_BYTES:
        return None
    focused = ["bunny", "armadillo"]
    if sum(bytes_for(entry) for entry in cases.values()
           if entry["case"]["geometry"] in focused) > MAX_ARRAY_BYTES:
        raise ValueError("the Bunny and Armadillo arrays exceed the baseline capacity estimate")
    print("Storing full output arrays for Bunny and Armadillo and digests for other cases.", flush=True)
    return focused


def _timings(
    source, staging, cases, binaries, runs, *, lock_fd,
    baseline=None, reference_root=None, launches=None, checkpoints=None,
    reference_cases=None, plan=None, expected_inputs=None, array_geometries=None,
):
    references = reference_cases or {}
    first_cases = cases | {cid: plan[cid] for cid in references}
    if not first_cases:
        return []
    config = {
        "binaries": str(binaries),
        "launches": launches or {},
        "array_geometries": array_geometries,
        "baseline_root": str(baseline[0]) if baseline else None,
        "baseline_cases": {cid: baseline[1][cid] for cid in cases if cid in baseline[1]} if baseline else {},
        "expected_inputs": expected_inputs or {},
    }
    results = []
    for index in range(runs if cases else 1):
        active = cases if index else first_cases
        request = config | {
            "cases": active,
            "sengi_cases": list(cases) if active.keys() != cases.keys() else None,
            "reference_cases": {} if index else references,
            "reference_root": str(reference_root) if not index and reference_root else None,
        }
        checkpoint = checkpoints / f"timing-{index + 1}.json" if checkpoints else None
        if checkpoint and checkpoint.is_file():
            print(f"Reusing completed timing run {index + 1}/{runs}", flush=True)
            measured = json.loads(checkpoint.read_text())
        else:
            print(f"Timing run {index + 1}/{runs}", flush=True)
            measured = _worker("timing", request, source, staging, gpu=0, lock_fd=lock_fd)
        if measured["cases"].keys() != active.keys():
            raise ValueError("timing worker returned an incomplete case matrix")
        if measured["reference_errors"]:
            raise ValueError(f"reference executions failed: {measured['reference_errors']}")
        if not index:
            for cid, names in references.items():
                if measured["cases"][cid].get("references", {}).keys() != set(names):
                    raise ValueError(f"incomplete reference measurements for case {cid}")
            if launches is None:
                config["launches"] = _launch_counts({cid: measured["cases"][cid] for cid in cases})
        if checkpoint and not checkpoint.exists():
            write_json(checkpoint, measured)
        results.append(measured)
    return results


def _previous_baseline(path, commit, env, toolkit):
    ancestors = git("rev-list", "--first-parent", commit).splitlines()[1:]
    for ancestor in ancestors:
        manifest = path.parent / ancestor / "baseline.json"
        if manifest.is_file():
            previous = json.loads(manifest.read_text())
            if (previous["schema"] == SCHEMA and previous["commit"] == ancestor
                    and previous["environment"] == env
                    and previous["codegen"]["hardware"]["cuda_toolkit"] == toolkit):
                return previous
    return None


def _case_scope(previous, codegen, inputs):
    old_kernels = previous["codegen"]["kernels"]
    old_cases = previous["codegen"]["cases"]
    same_inputs = {
        cid for cid, fixture in inputs.items()
        if cid in previous["cases"]
        and all(previous["cases"][cid].get(key) == value for key, value in fixture.items())
    }
    changed = {
        cid: entry for cid, entry in codegen["plan"].items()
        if cid not in same_inputs or cid not in old_cases
        or old_kernels[old_cases[cid]] != codegen["kernels"][codegen["cases"][cid]]
    }
    return changed, same_inputs


def _reference_scope(plan, previous, same_inputs, binaries, warp_adapter):
    from benchmarks.adapters import native

    identities = {
        (name, entry["primitive"])
        for entry in plan.values() for name in entry["references"] if name != "warp"
    }
    identities = {
        pair: native.execution_identity(*pair, binaries) for pair in sorted(identities)
    }
    refresh, inherited = {}, {}
    for cid, entry in plan.items():
        old = previous["cases"][cid]["references"] if cid in same_inputs else {}
        for name in entry["references"]:
            ref = old.get(name)
            if ref is not None:
                metadata = ref.get("metadata", {})
                if name == "warp":
                    same = previous.get("warp_adapter_sha256", warp_adapter) == warp_adapter
                else:
                    identity = identities[name, entry["primitive"]]
                    same = (ref.get("status") == "missing" if identity is None else all(
                        metadata.get(key, {}) == value for key, value in identity.items()
                    ))
                if same:
                    inherited.setdefault(cid, {})[name] = ref
                    continue
            refresh.setdefault(cid, []).append(name)
    return refresh, inherited, [[*pair, identity] for pair, identity in identities.items()]


def _copy_measurement(row, source, destination, keep):
    inherited = dict(row, source_baseline=row.get("source_baseline", source.name))
    key = inherited.get("outputs")
    if keep and key:
        original = source / "arrays" / f"{key}.npz"
        target = destination / "arrays" / original.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(original, target)
    elif not keep:
        inherited.pop("outputs", None)
    return inherited


def _controls_summary(runs):
    medians = [_control_medians(run) for run in runs]
    return {
        name: _milliseconds([{"median_ms": run[name]} for run in medians])
        for name in medians[0]
    }


def _record(path, commit, env, binaries, staging):
    source = _worktree(commit)
    build_record = binaries / "build.json"
    checkpoint_key = digest([
        commit, env, tree_hash(TOOL_ROOT), str(binaries),
        file_hash(build_record) if build_record.is_file() else None,
    ])
    checkpoints = path / "recording" / checkpoint_key
    config = {"binaries": str(binaries)}
    codegen_file = checkpoints / "codegen.json"
    if codegen_file.is_file():
        codegen = json.loads(codegen_file.read_text())
        print(f"Reusing codegen for {len(codegen['kernels'])} kernels", flush=True)
    else:
        codegen = _worker("codegen", config | {"preload_references": True}, source, staging, gpu=1)
        write_json(codegen_file, codegen)
        print(f"Bound {len(codegen['kernels'])} kernels in {codegen['wall_seconds']:.2f} s", flush=True)
    plan = codegen["plan"]
    previous = _previous_baseline(path, commit, env, codegen["hardware"]["cuda_toolkit"])
    input_rows = {}
    sengi_cases, same_inputs = plan, set()
    phases = {"codegen": codegen["wall_seconds"]}
    if previous:
        checked = _worker("fixtures", config | {"cases": plan}, source, staging, gpu=1)
        input_rows = checked["cases"]
        phases["fixture identities"] = checked["wall_seconds"]
        sengi_cases, same_inputs = _case_scope(previous, codegen, input_rows)
    warp_adapter = file_hash(TOOL_ROOT / "benchmarks" / "adapters" / "warp.py")
    references, inherited, artifacts = _reference_scope(plan, previous, same_inputs, binaries, warp_adapter)
    array_geometries = _array_geometry_scope(plan)
    control_check = []
    drift = []
    with timing_queue() as lock_fd:
        if previous:
            check = _worker("controls", config | {"runs": RUNS_REQUIRED},
                            source, staging, gpu=0, lock_fd=lock_fd)
            control_check = check["runs"]
            phases["control check"] = check["wall_seconds"]
            observed = _controls_summary(control_check)
            drift = [
                {"control": name, "change_pct": (row["median_ms"] / value - 1) * 100}
                for name, row in observed.items()
                for value in (previous["controls"][name]["median_ms"],)
                if abs(row["median_ms"] / value - 1) > 0.01
            ]
            if drift:
                sengi_cases = plan
                print(f"Control drift {drift}. Falling back to a full Sengi recording.", flush=True)
        print(f"Baseline scope {len(sengi_cases)} Sengi cases; "
              f"{sum(map(len, references.values()))} reference measurements", flush=True)
        runs_key = digest([
            previous["commit"] if previous else None, sorted(sengi_cases), references, artifacts, input_rows,
        ])
        runs = _timings(
            source, staging, sengi_cases, binaries, RUNS_REQUIRED,
            lock_fd=lock_fd, reference_root=path, checkpoints=checkpoints / runs_key,
            reference_cases=references, plan=plan, expected_inputs=input_rows,
            array_geometries=array_geometries,
        )
    phases["timing"] = sum(run["wall_seconds"] for run in runs)
    source_baseline = path.parent / previous["commit"] if previous else None
    first_run = runs[0]["cases"] if runs else {}
    table = {}
    for cid, entry in plan.items():
        keep = array_geometries is None or entry["case"]["geometry"] in array_geometries
        if cid in sengi_cases:
            rows = [run["cases"][cid] for run in runs]
            first = rows[0]
            if first["validation"] in BAD_OUTPUTS:
                raise ValueError(f"baseline answer fails validation for case {cid}: {first['validation']}")
            for row in rows[1:]:
                if any(row[key] != first[key] for key in ("geometry_sha256", "input_sha256")):
                    raise ValueError(f"baseline workload changed across runs for case {cid}")
            table[cid] = {
                **_milliseconds(rows),
                "geometry_sha256": first["geometry_sha256"],
                "input_sha256": first["input_sha256"],
                "output_sha256": sorted({row["output_sha256"] for row in rows}),
                "outputs": first.get("outputs"),
                "sm_clock_mhz": [row["metadata"]["sm_clock_mhz"] for row in rows],
                "launches": [row["metadata"]["launches"] for row in rows],
            }
        else:
            table[cid] = _copy_measurement(previous["cases"][cid], source_baseline, path, keep)
        table[cid]["references"] = {
            name: _copy_measurement(ref, source_baseline, path, keep)
            for name, ref in inherited.get(cid, {}).items()
        } | first_run.get(cid, {}).get("references", {})
    # Keep the control anchor that certified the carried timings.
    controls = previous["controls"] if previous and not drift else _controls_summary(runs)
    missing = sum(
        ref.get("status") == "missing" for row in table.values() for ref in row["references"].values()
    )
    size = sum(item.stat().st_size for item in (path / "arrays").glob("*.npz"))
    if size > MAX_ARRAY_BYTES:
        raise ValueError(f"baseline arrays exceeded the {MAX_ARRAY_BYTES:,} byte budget")
    write_json(path / "baseline.json", {
        "schema": SCHEMA, "commit": commit, "environment": env, "codegen": codegen,
        "cases": table, "controls": controls, "control_runs": [run["controls"] for run in runs],
        "control_check": control_check, "control_drift": drift,
        "timing_wall_seconds": phases["timing"], "wall_seconds": phases, "array_bytes": size,
        "missing_references": missing, "previous_baseline": previous["commit"] if previous else None,
        "retimed_cases": len(sengi_cases), "retimed_references": sum(map(len, references.values())),
        "warp_adapter_sha256": warp_adapter,
    })
    print("Baseline phases " + ", ".join(f"{key} {seconds:.2f} s" for key, seconds in phases.items()))
    print(f"Recorded {len(table)} cases, {missing} missing reference measurements, {size:,} array bytes at {path}")


def _changes(base, candidate):
    old, new = base["kernels"], candidate["kernels"]
    changes = {name: {"base": old.get(name), "candidate": new.get(name)}
               for name in sorted(old.keys() | new.keys()) if old.get(name) != new.get(name)}
    for name, pair in changes.items():
        before, after = pair["base"], pair["candidate"]
        kind = "new" if before is None else "removed" if after is None else "changed"
        print(f"{kind:7} {name}")
        for side, kernels in pair.items():
            for kernel in kernels or ():
                stats = "  ".join(f"{key}={kernel[key] if kernel[key] is not None else 'n/a'}" for key in STATS)
                print(f"  {side:9} {stats}")
    return changes


def _drift(baseline, runs):
    controls = baseline["controls"]
    return [
        {"run": index, "control": name, "change_pct": (value / controls[name]["median_ms"] - 1) * 100}
        for index, run in enumerate(runs, 1)
        for name, value in _control_medians(run).items()
        if abs(value / controls[name]["median_ms"] - 1) > 0.01
    ]


def _verdict(base, candidate):
    if base is None:
        return "new"
    threshold = max(2 * base["mad_ms"], 0.03 * base["median_ms"])
    deltas = [value - base["median_ms"] for value in candidate["run_medians_ms"]]
    if len(deltas) >= RUNS_REQUIRED and sum(d > threshold for d in deltas) >= RUNS_REQUIRED:
        return "regression"
    if all(d < -threshold for d in deltas):
        return "faster"
    return "same"


def _report(output, record):
    write_json(output / "changed.json", record)

    def csv_rows(stream):
        from io import StringIO

        buffer = StringIO()
        fields = ("case", "base_median_ms", "candidate_median_ms", "change_pct",
                  "base_mad_ms", "verdict", "validation", "reference",
                  "reference_median_ms", "sengi_over_reference")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for row in record["rows"]:
            values = {key: row.get(key) for key in fields}
            for name, ref in (row["references"] or {"unchecked": {}}).items():
                writer.writerow(values | {"reference": name,
                    "reference_median_ms": ref.get("median_ms"),
                    "sengi_over_reference": ref.get("sengi_over_reference")})
        stream.write(buffer.getvalue().encode())

    atomic_file(output / "changed.csv", csv_rows)


def _show(record):
    rows = record["rows"]
    if rows:
        print("Case | Base ms | Candidate ms | Change % | Base MAD ms | Verdict | Output | Reference ms / Sengi ratio")
        for row in rows:
            def fmt(key):
                return f"{row[key]:.6g}" if row.get(key) is not None else "—"

            refs = ", ".join(
                f"{name} {ref['median_ms']:.6g} / {ref['sengi_over_reference']:.3f}"
                for name, ref in row["references"].items() if "median_ms" in ref
            ) or "unchecked"
            print(" | ".join([row["case"], *map(fmt, ("base_median_ms", "candidate_median_ms",
                    "change_pct", "base_mad_ms")), row["verdict"], row["validation"], refs]))
    summary = record["summary"]
    print(f"{summary['changed_kernels']} changed/new/removed kernels, {summary['scoped_cases']} scoped cases")
    print("Wall time " + ", ".join(f"{phase} {seconds:.2f} s" for phase, seconds in record["wall_seconds"].items()))


def _row(case, current, base, times):
    candidate = _milliseconds(current)
    row = {
        "case": f"{case['geometry']}/{case['size']} {case['query']} {case['metric']} {case['workload']} "
                f"n={case['batch_size']} seed={case['seed']} {json.dumps(case['parameters'], sort_keys=True)}",
        "candidate_median_ms": candidate["median_ms"],
        "candidate_mad_ms": candidate["mad_ms"],
        "run_medians_ms": candidate["run_medians_ms"],
        "runs": current,
        "verdict": _verdict(times, candidate),
        "validation": next((run["validation"] for run in current if run["validation"] in BAD_OUTPUTS),
                           current[0]["validation"]),
        "references": {},
    }
    if times is not None:
        base_ms = times["median_ms"]
        row.update(base_median_ms=base_ms, base_mad_ms=times["mad_ms"],
                   change_pct=100 * (candidate["median_ms"] / base_ms - 1),
                   base_run_medians_ms=times["run_medians_ms"])
    if base:
        row["references"] = {
            name: {"median_ms": ref["median_ms"], "sengi_over_reference": candidate["median_ms"] / ref["median_ms"]}
            if "median_ms" in ref else ref for name, ref in base["references"].items()
        }
    return row


def main(args):
    started = monotonic()
    if args.force_drift and (args.codegen_only or args.record_baseline):
        raise ValueError("--force-drift requires candidate timing")
    cache_defaults()
    env = environment()
    if env["gpu0"]["compute_cap"] != env["gpu1"]["compute_cap"]:
        raise ValueError("GPU 0 and GPU 1 must have the same CUDA compute capability")
    baseline_env = {key: value for key, value in env.items() if key != "gpu1"}
    baseline_env["cuobjdump_sha256"] = file_hash(Path(cuobjdump()))
    commit = (git("rev-parse", "--verify", f"{args.base}^{{commit}}")
              if args.base else git("merge-base", "HEAD", "main"))
    if args.record_baseline:
        git("merge-base", "--is-ancestor", commit, "main")
    path = LAB / "sengi-baselines" / commit
    manifest = path / "baseline.json"
    binaries = args.binaries.resolve()
    with TemporaryDirectory(prefix="sengi-changed-") as directory:
        staging = Path(directory)
        if args.record_baseline:
            path.mkdir(parents=True, exist_ok=True)
            with (path / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if manifest.exists():
                    stored = json.loads(manifest.read_text())
                    if stored["schema"] != SCHEMA or stored["environment"] != baseline_env:
                        raise ValueError(f"existing baseline is for a different environment: {path}")
                    print(f"Baseline already recorded at {manifest}")
                else:
                    _record(path, commit, baseline_env, binaries, staging)
            print(f"Baseline command wall time {monotonic() - started:.2f} s")
            return 0
        if not manifest.is_file():
            raise ValueError(f"baseline {commit} is missing; use changed --record-baseline --base {commit}")
        base = json.loads(manifest.read_text())
        if base["schema"] != SCHEMA or base["commit"] != commit or base["environment"] != baseline_env:
            raise ValueError(f"baseline does not match the commit, GPU UUID and environment: {manifest}")
        suffix = "codegen" if args.codegen_only else f"runs-{args.runs}"
        if args.force_drift:
            suffix += "-forced-drift"
        state = record_path(suite_env=env) / "changed" / commit
        state.mkdir(parents=True, exist_ok=True)
        with (state / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _compare(args, base, path, baseline_env, binaries, staging, started, state, suffix)


def _compare(args, base, path, baseline_env, binaries, staging, started, state, suffix):
    commit = base["commit"]
    source_tree = state.parents[2].name
    ledger = state / suffix
    if (ledger / "changed.json").exists() and not args.force_drift:
        previous = json.loads((ledger / "changed.json").read_text())
        print(f"Reusing {ledger}")
        _show(previous)
        if args.output:
            _report(args.output, previous)
        return previous["summary"]["exit_status"]

    codegen_file = state / "codegen.json"
    if codegen_file.is_file():
        current = json.loads(codegen_file.read_text())
        codegen_seconds = 0.0
    else:
        current = _worker("codegen", {"binaries": str(binaries)}, ROOT, staging, gpu=1)
        if tree_hash() != source_tree:
            raise ValueError("the candidate tree changed during code generation")
        write_json(codegen_file, current)
        codegen_seconds = current["wall_seconds"]
    if current["hardware"]["cuda_toolkit"] != base["codegen"]["hardware"]["cuda_toolkit"]:
        raise ValueError("the candidate Warp CUDA toolkit differs from the baseline")
    changes = _changes(base["codegen"], current)
    old_cases, old_kernels = base["codegen"]["cases"], base["codegen"]["kernels"]
    in_scope = {
        cid: current["plan"][cid]
        for cid, kernel in current["cases"].items()
        if kernel in changes or (
            cid in old_cases and old_kernels[old_cases[cid]] != current["kernels"][kernel]
        )
    }
    phases = {"codegen": codegen_seconds}
    drift = []
    rows = []
    timing_runs = []
    reruns = []
    if in_scope and not args.codegen_only:
        launches = _launch_counts(base["cases"])
        with timing_queue() as lock_fd:
            phase = monotonic()
            timing_runs = _timings(ROOT, staging, in_scope, binaries, args.runs,
                                   baseline=(path, base["cases"]), launches=launches, lock_fd=lock_fd)
            phases["candidate timing"] = monotonic() - phase
            drift = _drift(base, timing_runs)
            if args.force_drift:
                drift.append({"forced": True})
            times = base["cases"]
            if drift:
                scope = {cid: base["codegen"]["plan"][cid] for cid in in_scope if cid in times}
                print(f"Control drift {drift}. Re-timing only {len(scope)} baseline cases.", flush=True)
                phase = monotonic()
                if scope:
                    reruns = _timings(_worktree(commit), staging, scope, binaries,
                                      RUNS_REQUIRED, launches=launches, lock_fd=lock_fd)
                    times = {cid: _milliseconds([run["cases"][cid] for run in reruns]) for cid in scope}
                phases["baseline re-timing"] = monotonic() - phase
        rows = [
            _row(entry["case"], [run["cases"][cid] for run in timing_runs],
                 base["cases"].get(cid), times.get(cid))
            for cid, entry in in_scope.items()
        ]
    status = int(any(row["verdict"] == "regression" or row["validation"] in BAD_OUTPUTS for row in rows))
    if tree_hash() != source_tree:
        raise ValueError("the candidate tree changed during measurement")
    record = {
        "tree": source_tree,
        "summary": {"changed_kernels": len(changes), "scoped_cases": len(in_scope), "exit_status": status},
        "base": commit, "candidate": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")), "environment": baseline_env,
        "changes": changes, "scope": in_scope, "drift": drift, "rows": rows,
        "control_runs": [run["controls"] for run in timing_runs],
        "drift_timing_runs": reruns,
        "wall_seconds": phases | {"total": monotonic() - started},
    }
    _report(ledger, record)
    if args.output:
        _report(args.output, record)
    _show(record)
    print(f"Recorded {ledger}")
    return status
