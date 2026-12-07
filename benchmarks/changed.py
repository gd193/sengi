"""Record a main baseline and gate changed kernels and prepared workloads."""

import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic

from benchmarks.codegen import STATS, cuobjdump
from benchmarks.execution import FIXTURE_KEYS, INDEX_KEYS, INVALID_OUTPUTS, Timing, control_drift
from benchmarks.gpu import cache_defaults, cache_root, gpu_environment, timing_queue, work_root
from benchmarks.ledger import ROOT, TOOL_ROOT, environment, git, record_path, tree_hash
from benchmarks.results import atomic_file, digest, file_hash, write_json

SCHEMA = 2
RUNS_REQUIRED = 3
MAX_ARRAY_BYTES = 20_000_000_000
INCONCLUSIVE = 3


def _suite_root(source):
    if (source / "benchmarks" / "changed_worker.py").is_file():
        return source
    # The first baseline predates the recorder. Use the instrumented adapters
    # with that commit's Sengi package. Subsequent commits supply their suite.
    return TOOL_ROOT


def _worker(mode, config, source, staging, gpu, *, lock_fd=None):
    request = staging / "request.json"
    output = staging / "response.json"
    write_json(request, config)
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": gpu_environment(gpu)["uuid"],
        "PYTHONPATH": os.pathsep.join((str(source / "src"), str(_suite_root(source)))),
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
    expected_tree = git("rev-parse", f"{commit}^{{tree}}")
    if git("rev-parse", "HEAD") == commit and tree_hash() == expected_tree:
        return ROOT
    path = cache_root() / "worktrees" / commit
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            git("worktree", "add", "--detach", str(path), commit)
        if git("rev-parse", "HEAD", root=path) != commit or tree_hash(path) != expected_tree:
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


def _timings(source, staging, cases, binaries, runs, *, lock_fd, anchor,
             baseline_cases=None, references=None, refresh=None, recording=None,
             launches=None, expected_inputs=None, warm_retry=False, arithmetic="fp32"):
    if not cases:
        return [], []
    config = {
        "binaries": str(binaries),
        "cases": cases,
        "launches": {cid: count for cid, count in (launches or {}).items() if cid in cases},
        "baseline_cases": {cid: row for cid, row in (baseline_cases or {}).items() if cid in cases},
        "expected_inputs": expected_inputs or {},
        "recording": recording is not None,
        "reference_root": str(recording) if recording else None,
        "control_anchor": anchor,
        "arithmetic": arithmetic,
    }
    refs = dict(references or {})
    results = []
    for index in range(runs):
        request = config | {
            "references": refs,
            "refresh_references": refresh if index == 0 and refresh else {},
            "save_outputs": recording is not None and index == 0,
            "warm_retry": warm_retry and index == 0,
        }
        checkpoint = recording / f"timing-{index + 1}.json" if recording else None
        if checkpoint and checkpoint.is_file():
            print(f"Reusing completed timing run {index + 1}/{runs}", flush=True)
            measured = json.loads(checkpoint.read_text())
        else:
            print(f"Timing run {index + 1}/{runs}", flush=True)
            measured = _worker("timing", request, source, staging, gpu=0, lock_fd=lock_fd)
        results.append(measured)
        if measured["drift"]:
            return results, [dict(issue, run=index + 1) for issue in measured["drift"]]
        if measured["reference_errors"]:
            raise ValueError(f"reference executions failed: {measured['reference_errors']}")
        if measured["cases"].keys() != cases.keys():
            raise ValueError("timing worker returned an incomplete case matrix")
        if not index:
            for cid, row in measured["cases"].items():
                config["launches"].setdefault(cid, row["metadata"]["launches"])
                measured_refs = row.get("references", {})
                if measured_refs.keys() != set((refresh or {}).get(cid, ())):
                    raise ValueError(f"incomplete reference measurements for case {cid}")
                refs[cid] = refs.get(cid, {}) | measured_refs
        for cid, row in measured["cases"].items():
            if row["metadata"]["launches"] != config["launches"][cid]:
                raise ValueError(f"launch tier changed while timing case {cid}")
        if checkpoint and not checkpoint.exists():
            write_json(checkpoint, measured)
    return results, []


def _control_launches():
    from benchmarks.controls import CONTROL_LAUNCHES

    return CONTROL_LAUNCHES


def _previous_baseline(path, commit, env, arithmetic):
    ancestors = git("rev-list", "--first-parent", commit).splitlines()[1:]
    for ancestor in ancestors:
        manifest = path.parent / ancestor / "baseline.json"
        if manifest.is_file():
            previous = json.loads(manifest.read_text())
            if (previous["schema"] == SCHEMA and previous["commit"] == ancestor
                    and previous["codegen"].get("arithmetic") == arithmetic
                    and previous["environment"] == env
                    and previous.get("control_launches") == _control_launches()):
                return previous
    return None


def _case_scope(previous, codegen, inputs):
    old_kernels = previous["codegen"]["kernels"]
    old_cases = previous["codegen"]["cases"]
    same_inputs = {
        cid for cid, fixture in inputs.items()
        if cid in previous["cases"]
        and all(previous["cases"][cid].get(key) == fixture[key] for key in FIXTURE_KEYS)
    }
    changed = {
        cid: entry for cid, entry in codegen["plan"].items()
        if cid not in same_inputs or cid not in old_cases
        or previous["cases"][cid].get("index_sha256") != inputs[cid]["index_sha256"]
        or old_kernels[old_cases[cid]] != codegen["kernels"][codegen["cases"][cid]]
    }
    return changed, same_inputs


def _reference_identities(plan, binaries, suite):
    from dataclasses import asdict

    from benchmarks.adapters import native

    settings = asdict(Timing(repeats=5, warmups=3))
    settings.pop("binaries")
    common = file_hash(suite / "benchmarks" / "execution.py")
    owners = {
        "warp": digest([file_hash(suite / "benchmarks" / name)
                        for name in ("adapters/warp.py", "timing.py")]),
        "native": file_hash(suite / "benchmarks" / "adapters" / "native.py"),
    }
    pairs = {(name, entry["primitive"]) for entry in plan.values() for name in entry["references"]}
    identities = {}
    for name, primitive in sorted(pairs):
        binary = {} if name == "warp" else native.execution_identity(name, primitive, binaries)
        identities[name, primitive] = (
            digest([common, owners["warp" if name == "warp" else "native"], settings, binary])
            if binary is not None else None
        )
    return identities


def _reference_scope(plan, previous, same_inputs, identities):
    refresh, inherited = {}, {}
    for cid, entry in plan.items():
        old = previous["cases"][cid]["references"] if cid in same_inputs else {}
        for name in entry["references"]:
            ref = old.get(name)
            identity = identities[name, entry["primitive"]]
            if ref and identity and ref.get("identity") == identity and "outputs" in ref:
                inherited.setdefault(cid, {})[name] = ref
            else:
                refresh.setdefault(cid, []).append(name)
    return refresh, inherited


def _with_array_roots(references, root):
    return {cid: {name: dict(ref, array_root=str(root)) for name, ref in refs.items()}
            for cid, refs in references.items()}


def _copy_measurement(row, source, destination, keep, *, source_commit=None):
    measurement = {key: value for key, value in row.items() if key != "array_root"}
    if source_commit:
        measurement.setdefault("source_baseline", source_commit)
    if keep and measurement.get("outputs"):
        original = source / "arrays" / f"{measurement['outputs']}.npz"
        target = destination / "arrays" / original.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(original, target)
    elif not keep:
        measurement.pop("outputs", None)
    return measurement


def _controls_summary(runs):
    medians = [_control_medians(run) for run in runs]
    return {
        name: _milliseconds([{"median_ms": run[name]} for run in medians])
        for name in medians[0]
    }


def _record(path, commit, env, binaries, staging, *, stored, arithmetic):
    source = _worktree(commit)
    suite = _suite_root(source)
    build_record = binaries / "build.json"
    checkpoint_key = digest([
        commit, env, arithmetic, tree_hash(suite), str(binaries),
        file_hash(build_record) if build_record.is_file() else None,
        file_hash(path / "baseline.json") if stored else None,
    ])
    checkpoints = path / "recording" / checkpoint_key
    config = {"binaries": str(binaries), "arithmetic": arithmetic}
    codegen_file = checkpoints / "codegen.json"
    if codegen_file.is_file():
        codegen = json.loads(codegen_file.read_text())
        print(f"Reusing codegen for {len(codegen['kernels'])} kernels", flush=True)
    else:
        codegen = _worker("codegen", config | {"preload_references": True}, source, staging, gpu=1)
        write_json(codegen_file, codegen)
        print(f"Bound {len(codegen['kernels'])} kernels in {codegen['wall_seconds']:.2f} s", flush=True)
    if codegen.get("arithmetic") != arithmetic:
        raise ValueError(f"baseline codegen must declare {arithmetic} arithmetic")
    if codegen["hardware"]["cuda_toolkit"] != env["cuda_toolkit"]:
        raise ValueError("GPU 1 codegen used a different CUDA toolkit")
    plan = codegen["plan"]
    identities = _reference_identities(plan, binaries, suite)
    validation_identity = digest([
        file_hash(suite / "benchmarks" / name)
        for name in ("queries/validation.py", "expected_mismatches.py", "runner.py", "changed_worker.py")
    ])
    previous = None if stored else _previous_baseline(path, commit, env, arithmetic)
    expected_inputs = {}
    preflight, drift_attempts = [], []
    phases = {"codegen": codegen["wall_seconds"]}
    with timing_queue() as lock_fd:
        if previous:
            check = _worker("controls", config | {"runs": RUNS_REQUIRED},
                            source, staging, gpu=0, lock_fd=lock_fd)
            preflight = check["runs"]
            phases["control check"] = check["wall_seconds"]
            issues = [dict(issue, run=index) for index, run in enumerate(preflight, 1)
                      for issue in control_drift(run["controls"], previous["controls"])]
            if issues:
                drift_attempts.append({"controls": preflight, "drift": issues})
                previous = None
                print(f"Preflight control drift {issues}. Recording all Sengi and reference measurements.", flush=True)

        runs = []
        if previous:
            checked = _worker("fixtures", config | {"cases": plan}, source, staging, gpu=1)
            expected_inputs = checked["cases"]
            phases["fixture identities"] = checked["wall_seconds"]
            sengi_cases, same_inputs = _case_scope(previous, codegen, expected_inputs)
            refresh, inherited = _reference_scope(plan, previous, same_inputs, identities)
            # Each newly timed reference needs validation against every admitted Sengi
            # digest. Re-time Sengi so every measured answer can be checked.
            sengi_cases.update({cid: plan[cid] for cid in refresh})
            if previous.get("validation_identity") != validation_identity:
                sengi_cases = plan
            previous_root = path.parent / previous["commit"] / previous["array_directory"]
            print(f"Incremental scope {len(sengi_cases)} Sengi cases; "
                  f"{sum(map(len, refresh.values()))} reference measurements", flush=True)
            for attempt in range(2):
                run_key = digest([previous["commit"], previous["controls"], sorted(sengi_cases), refresh,
                                  sorted((list(pair), key) for pair, key in identities.items()), expected_inputs])
                recording = checkpoints / f"incremental-{run_key}-{attempt}"
                runs, issues = _timings(
                    source, staging, sengi_cases, binaries, RUNS_REQUIRED,
                    lock_fd=lock_fd, anchor=previous["controls"], recording=recording, arithmetic=arithmetic,
                    launches={cid: row["launches"] for cid, row in previous["cases"].items()},
                    references=_with_array_roots(inherited, previous_root),
                    refresh=refresh, expected_inputs=expected_inputs, warm_retry=bool(attempt),
                )
                if not issues:
                    break
                drift_attempts.append({"controls": [run["controls"] for run in runs], "drift": issues})
                shutil.rmtree(recording, ignore_errors=True)
                print(f"Timing worker control drift {issues}. " +
                      ("Recording all Sengi and reference measurements." if attempt else "Retrying after GPU warm-up."),
                      flush=True)
            if issues:
                previous = None
        if not previous:
            sengi_cases = plan
            refresh = {cid: entry["references"] for cid, entry in plan.items() if entry["references"]}
            inherited = {}
            recording = checkpoints / ("full-" + digest(sorted(
                (list(pair), key) for pair, key in identities.items())))
            print(f"Full scope {len(sengi_cases)} Sengi cases; "
                  f"{sum(map(len, refresh.values()))} reference measurements", flush=True)
            runs, _ = _timings(
                source, staging, sengi_cases, binaries, RUNS_REQUIRED,
                lock_fd=lock_fd, anchor=None, recording=recording, arithmetic=arithmetic,
                refresh=refresh, expected_inputs=expected_inputs,
            )

    phases["timing"] = sum(run["wall_seconds"] for run in runs)
    array_geometries = _array_geometry_scope(plan)
    array_directory = f"measurements/{checkpoint_key}"
    destination = path / array_directory
    table = {}
    for cid, entry in plan.items():
        keep = array_geometries is None or entry["case"]["geometry"] in array_geometries
        fresh_refs = {}
        if cid in sengi_cases:
            rows = [run["cases"][cid] for run in runs]
            first = rows[0]
            for row in rows:
                if row["validation"] in INVALID_OUTPUTS or any(row[key] != first[key] for key in INDEX_KEYS):
                    raise ValueError(f"invalid or changed prepared fixture across baseline runs for {cid}")
            measurement = {
                **_milliseconds(rows),
                **{key: first[key] for key in INDEX_KEYS},
                "output_sha256": sorted({row["output_sha256"] for row in rows}),
                "outputs": first["outputs"],
                "sm_clock_mhz": [row["metadata"]["sm_clock_mhz"] for row in rows],
                "launches": first["metadata"]["launches"],
            }
            table[cid] = _copy_measurement(measurement, recording, destination, keep)
            fresh_refs = {
                name: _copy_measurement(dict(ref, identity=identities[name, entry["primitive"]]),
                                        recording, destination, keep)
                for name, ref in first["references"].items()
            }
        else:
            table[cid] = _copy_measurement(previous["cases"][cid], previous_root, destination, keep,
                                           source_commit=previous["commit"])
        table[cid]["references"] = fresh_refs | {
            name: _copy_measurement(ref, previous_root, destination, keep, source_commit=previous["commit"])
            for name, ref in inherited.get(cid, {}).items()
        }
    controls = previous["controls"] if previous else _controls_summary(runs)
    missing = sum(
        ref.get("status") == "missing" for row in table.values() for ref in row["references"].values()
    )
    size = sum(item.stat().st_size for item in (destination / "arrays").glob("*.npz"))
    if size > MAX_ARRAY_BYTES:
        raise ValueError(f"baseline arrays exceeded the {MAX_ARRAY_BYTES:,} byte budget")
    write_json(path / "baseline.json", {
        "schema": SCHEMA, "commit": commit, "environment": env, "codegen": codegen,
        "cases": table, "controls": controls, "control_runs": [run["controls"] for run in runs],
        "control_launches": _control_launches(),
        "control_check": preflight, "drift_attempts": drift_attempts,
        "timing_wall_seconds": phases["timing"], "wall_seconds": phases, "array_bytes": size,
        "array_directory": array_directory, "validation_identity": validation_identity,
        "missing_references": missing, "previous_baseline": previous["commit"] if previous else None,
        "retimed_cases": len(sengi_cases), "retimed_references": sum(map(len, refresh.values())),
    })
    shutil.rmtree(checkpoints)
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


def _verdict(base, candidate):
    if base is None:
        return "new"
    threshold = max(2 * base["mad_ms"], 0.03 * base["median_ms"])
    deltas = [value - base["median_ms"] for value in candidate["run_medians_ms"]]
    if len(deltas) == 1:
        if abs(deltas[0]) <= threshold:
            return "inconclusive"
        return "directionally faster" if deltas[0] < 0 else "directionally slower"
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
    for row in rows:
        failures = {
            check["reason"] for run in row["runs"] for check in run.get("checks", {}).values()
            if check["status"] == "xpass"
        }
        for reason in sorted(failures):
            print(f"XPASS {row['case']}: {reason}")
    summary = record["summary"]
    if summary["exit_status"] == INCONCLUSIVE:
        print(f"INCONCLUSIVE: GPU controls drifted after retry. Re-record main's baseline with "
              f"`python -m benchmarks changed --record-baseline --base {record['base']} --arithmetic {record['arithmetic']}` "
              "in a main worktree using the same reference binaries.")
    print(f"{summary['changed_kernels']} changed/new/removed kernels, {summary['scoped_cases']} scoped cases")
    print("Wall time " + ", ".join(f"{phase} {seconds:.2f} s" for phase, seconds in record["wall_seconds"].items()))


def _row(case, current, base):
    candidate = _milliseconds(current)
    row = {
        "case": f"{case['geometry']}/{case['size']} {case['query']} {case['metric']} {case['workload']} "
                f"n={case['batch_size']} seed={case['seed']} {json.dumps(case['parameters'], sort_keys=True)}",
        "candidate_median_ms": candidate["median_ms"],
        "candidate_mad_ms": candidate["mad_ms"],
        "run_medians_ms": candidate["run_medians_ms"],
        "runs": current,
        "verdict": _verdict(base, candidate),
        "validation": next((run["validation"] for run in current if run["validation"] in INVALID_OUTPUTS),
                           current[0]["validation"]),
        "references": {},
    }
    if base:
        base_ms = base["median_ms"]
        row.update(base_median_ms=base_ms, base_mad_ms=base["mad_ms"],
                   change_pct=100 * (candidate["median_ms"] / base_ms - 1),
                   base_run_medians_ms=base["run_medians_ms"], launches=base["launches"])
        row["references"] = {
            name: {"median_ms": ref["median_ms"], "sengi_over_reference": candidate["median_ms"] / ref["median_ms"]}
            if "median_ms" in ref else ref for name, ref in base["references"].items()
        }
    return row


def _inspect_case(location, case_id, arithmetic, binaries, staging):
    folder = location / "inspection" / arithmetic / digest(case_id)
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / "codegen.json"
    started = monotonic()
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if snapshot.is_file():
            focused = json.loads(snapshot.read_text())
        else:
            focused = _worker("codegen", {"binaries": str(binaries), "arithmetic": arithmetic,
                                          "case_id": case_id}, ROOT, staging, gpu=1)
            if tree_hash() != location.parent.name:
                raise ValueError("the candidate tree changed during inspection")
            sass = subprocess.check_output([cuobjdump(), "--dump-sass", focused["cubin"]])
            atomic_file(folder / "kernel.sass", lambda stream: stream.write(sass))
            write_json(snapshot, focused)
    return folder, focused | {"inspection_seconds": monotonic() - started}


def main(args):
    started = monotonic()
    if args.force_drift and (args.codegen_only or args.record_baseline or args.inspect is not None):
        raise ValueError("--force-drift requires candidate timing")
    if args.scope_from and (args.codegen_only or args.record_baseline or args.inspect is not None):
        raise ValueError("--scope-from requires candidate timing")
    cache_defaults()
    import warp as wp

    env = environment()
    env["cuda_toolkit"] = list(wp.get_cuda_toolkit_version())
    env["cuobjdump_sha256"] = file_hash(Path(cuobjdump()))
    if env["gpu0"]["compute_cap"] != env["gpu1"]["compute_cap"]:
        raise ValueError("GPU 0 and GPU 1 must have the same CUDA compute capability")
    baseline_env = {key: value for key, value in env.items() if key != "gpu1"}
    commit = (git("rev-parse", "--verify", f"{args.base}^{{commit}}")
              if args.base else git("merge-base", "HEAD", "main"))
    if args.record_baseline:
        git("merge-base", "--is-ancestor", commit, "main")
    baseline_root = work_root() / "sengi-baselines"
    if args.arithmetic != "fp32":
        baseline_root /= args.arithmetic
    path = baseline_root / commit
    manifest = path / "baseline.json"
    binaries = args.binaries.resolve()
    with TemporaryDirectory(prefix="sengi-changed-") as directory:
        staging = Path(directory)
        case_id = args.inspect if args.inspect is not None else args.experiment
        focused = None
        if case_id is not None:
            location = record_path(suite_env=env)
            folder, focused = _inspect_case(location, case_id, args.arithmetic, binaries, staging)
            if args.inspect is not None:
                for kernel in focused["kernels"][focused["cases"][case_id]]:
                    print("  ".join(f"{key}={kernel[key]}" for key in STATS))
                print(f"SASS: {folder / 'kernel.sass'}")
                print(f"Recorded {folder / 'codegen.json'}")
                if args.output and args.output.resolve() != folder.resolve():
                    write_json(args.output / "codegen.json", focused)
                    shutil.copyfile(folder / "kernel.sass", args.output / "kernel.sass")
                return 0
        if args.record_baseline:
            path.mkdir(parents=True, exist_ok=True)
            with (path / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                _record(path, commit, baseline_env, binaries, staging, stored=manifest.exists(), arithmetic=args.arithmetic)
            print(f"Baseline command wall time {monotonic() - started:.2f} s")
            return 0
        if not manifest.is_file():
            raise ValueError(f"{args.arithmetic} baseline {commit} is missing; use changed --record-baseline --base {commit} --arithmetic {args.arithmetic}")
        base = json.loads(manifest.read_text())
        if base["codegen"].get("arithmetic") != args.arithmetic:
            raise ValueError(f"baseline must declare {args.arithmetic} arithmetic: {manifest}")
        if base["schema"] != SCHEMA:
            raise ValueError(f"baseline format changed; re-record {commit} from a main worktree")
        if base["commit"] != commit or base["environment"] != baseline_env:
            raise ValueError(f"baseline does not match the commit, GPU UUID and environment: {manifest}")
        if not args.codegen_only and base.get("control_launches") != _control_launches():
            raise ValueError(f"baseline GPU controls use an old graph size; re-record {commit} from a main worktree")
        runs = 1 if args.experiment is not None else RUNS_REQUIRED
        suffix = f"codegen-{args.arithmetic}" if args.codegen_only else f"runs-{runs}-{args.arithmetic}"
        if args.experiment is not None:
            suffix += f"-case-{digest(args.experiment)}"
        if args.force_drift:
            suffix += "-forced-drift"
        scope_snapshot = None
        if args.scope_from:
            scope_snapshot = file_hash(args.scope_from)
            suffix += f"-scope-{scope_snapshot}"
        state = record_path(suite_env=env) / "changed" / commit / file_hash(manifest)
        if focused is not None and state.parents[3].name != location.parent.name:
            raise ValueError("the candidate tree changed after inspection")
        state.mkdir(parents=True, exist_ok=True)
        with (state / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _compare(args, base, path, baseline_env, binaries, staging, started, state, suffix, scope_snapshot, focused=focused)


def _compare(args, base, path, baseline_env, binaries, staging, started, state, suffix, scope_snapshot, *, focused=None):
    commit = base["commit"]
    source_tree = state.parents[3].name
    ledger = state / suffix
    report = ledger / "changed.json"
    previous = json.loads(report.read_text()) if report.exists() and not args.force_drift else None
    if previous and previous["summary"]["exit_status"] != INCONCLUSIVE:
        print(f"Reusing {ledger}")
        _show(previous)
        if args.output:
            _report(args.output, previous)
        return previous["summary"]["exit_status"]

    scope_base = base["codegen"]
    if scope_snapshot:
        scope_base = json.loads(args.scope_from.read_text())
        if file_hash(args.scope_from) != scope_snapshot:
            raise ValueError("the codegen scope snapshot changed during measurement")
        if scope_base.get("arithmetic") != args.arithmetic:
            raise ValueError(f"the codegen scope snapshot does not declare {args.arithmetic} arithmetic")

    codegen_file = state / f"codegen-{args.arithmetic}.json"
    if focused is not None:
        current = focused
        codegen_seconds = focused["inspection_seconds"]
    elif codegen_file.is_file():
        current = json.loads(codegen_file.read_text())
        codegen_seconds = 0.0
    else:
        current = _worker("codegen", {"binaries": str(binaries), "arithmetic": args.arithmetic}, ROOT, staging, gpu=1)
        if tree_hash() != source_tree:
            raise ValueError("the candidate tree changed during code generation")
        write_json(codegen_file, current)
        codegen_seconds = current["wall_seconds"]
    if current["hardware"]["cuda_toolkit"] != base["codegen"]["hardware"]["cuda_toolkit"]:
        raise ValueError("the candidate Warp CUDA toolkit differs from the baseline")
    comparison = base["codegen"]
    if focused is not None:
        comparison = {"kernels": {k: v for k, v in comparison["kernels"].items() if k in current["kernels"]}}
    changes = _changes(comparison, current)
    if scope_snapshot and scope_base["hardware"] != current["hardware"]:
        raise ValueError("the codegen scope snapshot uses different hardware or CUDA")
    old_cases, old_kernels = scope_base["cases"], scope_base["kernels"]
    in_scope = {
        cid: current["plan"][cid]
        for cid, kernel in current["cases"].items()
        if (scope_snapshot is None and kernel in changes)
        or cid not in old_cases
        or old_kernels[old_cases[cid]] != current["kernels"][kernel]
    }
    # A host packing change can affect timing while producing identical cubins.
    # A caller-supplied codegen snapshot explicitly requests kernel-only scope.
    unchecked = {cid: entry for cid, entry in current["plan"].items() if cid not in in_scope}
    if unchecked and not args.codegen_only and scope_snapshot is None:
        fixtures = _worker("fixtures", {"cases": unchecked, "binaries": str(binaries),
                                        "arithmetic": args.arithmetic}, ROOT, staging, gpu=1)
        affected, _ = _case_scope(base, current | {"plan": unchecked}, fixtures["cases"])
        in_scope.update(affected)
    if args.experiment is not None:
        cid = args.experiment
        if cid not in in_scope:
            raise ValueError("experiment case is absent from the changed scope; inspect changed.json")
        in_scope = {cid: in_scope[cid]}
        # Baselines record aggregate worker time, including fixture setup. An
        # incremental record with no timed cases supplies no per-case estimate.
        estimated = base["wall_seconds"].get("control check", 0.0)
        if base["retimed_cases"]:
            estimated += base["timing_wall_seconds"] / (RUNS_REQUIRED * base["retimed_cases"])
        row = base["cases"].get(cid)
        if row:
            estimated = max(estimated, 5 * row["median_ms"] * row["launches"] / 1000)
        print(f"Experiment {cid} {in_scope[cid]['case']}, estimated {estimated:.1f} s "
              "(baseline approximation), budget 300 s", flush=True)
    phases = {"codegen": codegen_seconds}
    attempts = []
    rows = []
    timing_runs = []
    issues = []
    if in_scope and not args.codegen_only:
        launches = {cid: row["launches"] for cid, row in base["cases"].items()}
        references = _with_array_roots(
            {cid: base["cases"][cid]["references"] for cid in in_scope if cid in base["cases"]},
            path / base["array_directory"],
        )
        with timing_queue() as lock_fd:
            phase = monotonic()
            for attempt in range(2):
                timing_runs, issues = _timings(
                    ROOT, staging, in_scope, binaries, 1 if args.experiment is not None else RUNS_REQUIRED, lock_fd=lock_fd,
                    anchor=base["controls"], baseline_cases=base["cases"],
                    references=references, launches=launches, warm_retry=bool(attempt),
                    arithmetic=args.arithmetic,
                )
                if args.force_drift:
                    issues.append({"forced": True})
                attempts.append({"controls": [run["controls"] for run in timing_runs], "drift": issues})
                if not issues:
                    break
                print(f"Control drift {issues}." + ("" if attempt else " Retrying after GPU warm-up."), flush=True)
            phases["candidate timing"] = monotonic() - phase
        if not issues:
            rows = [
                _row(entry["case"], [run["cases"][cid] for run in timing_runs],
                     base["cases"].get(cid))
                for cid, entry in in_scope.items()
            ]
    failed = any(row["verdict"] == "regression" or row["validation"] in INVALID_OUTPUTS for row in rows)
    status = INCONCLUSIVE if issues else int(failed)
    if tree_hash() != source_tree:
        raise ValueError("the candidate tree changed during measurement")
    record = {
        "tree": source_tree,
        "arithmetic": args.arithmetic,
        "summary": {"changed_kernels": len(changes), "scoped_cases": len(in_scope), "exit_status": status},
        "base": commit, "candidate": git("rev-parse", "HEAD"),
        "dirty": source_tree != git("rev-parse", "HEAD^{tree}"), "environment": baseline_env,
        "changes": changes, "scope": in_scope, "rows": rows,
        "timing_attempts": attempts,
        "wall_seconds": phases | {"total": monotonic() - started},
    }
    if scope_snapshot:
        record["scope_snapshot_sha256"] = scope_snapshot
    _report(ledger, record)
    if args.output:
        _report(args.output, record)
    _show(record)
    print(f"Recorded {ledger}")
    return status
