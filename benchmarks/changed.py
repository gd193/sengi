"""Record a main baseline and gate changed kernels and prepared workloads."""

import fcntl
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from benchmarks import discovery, processes, recording, regression
from benchmarks.codegen import STATS, cuobjdump
from benchmarks.execution import (
    INVALID_OUTPUTS,
)
from benchmarks.gpu import (
    cache_defaults,
    reserve_gpu,
    work_root,
)
from benchmarks.ledger import ROOT, TOOL_ROOT, environment, git, record_path, tree_hash
from benchmarks.planner import acceptance_scope
from benchmarks.regression import INCONCLUSIVE, RUNS_REQUIRED
from benchmarks.results import (
    atomic_file,
    digest,
    file_hash,
    write_json,
)
from benchmarks.storage import (
    BASELINE_LIMIT,
    budget,
    read_record,
    save_record,
)


def _inspect_case(location, case_id, arithmetic, binaries, staging, gpu, prepare_gpu):
    folder = location / "inspection" / arithmetic / digest(case_id)
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / "codegen.json"
    started = monotonic()
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if snapshot.is_file():
            focused = read_record(snapshot)
        else:
            focused = processes.codegen(
                {
                    "binaries": str(binaries),
                    "arithmetic": arithmetic,
                    "case_id": case_id,
                },
                ROOT,
                staging,
                gpu,
                prepare_gpu,
            )
            if tree_hash() != location.parent.name:
                raise ValueError("the candidate tree changed during inspection")
            sass = subprocess.check_output(
                [cuobjdump(), "--dump-sass", focused["cubin"]]
            )
            atomic_file(folder / "kernel.sass", lambda stream: stream.write(sass))
            save_record(snapshot, focused)
    return folder, focused | {"inspection_seconds": monotonic() - started}


def main(args):
    started = monotonic()
    if args.force_drift and (
        args.codegen_only or args.record_baseline or args.inspect is not None
    ):
        raise ValueError("--force-drift requires candidate timing")
    cache_defaults()
    commit = (
        git("rev-parse", "--verify", f"{args.base}^{{commit}}")
        if args.base
        else git("merge-base", "HEAD", "main")
    )
    if args.record_baseline:
        git("merge-base", "--is-ancestor", commit, "main")
    tools = {
        "protocol": discovery.protocol_identity(),
        "cuobjdump_sha256": file_hash(Path(cuobjdump())),
    }

    def baseline_path(env):
        return (
            work_root()
            / "sengi-baselines"
            / args.arithmetic
            / env["gpu"]["uuid"]
            / digest(env)
            / commit
        )

    def eligible(info):
        return (
            args.record_baseline
            or args.inspect is not None
            or (baseline_path(environment(info) | tools) / "baseline.json").is_file()
        )

    with reserve_gpu(
        args.gpu,
        eligible=eligible,
        reason=f"has no matching {args.arithmetic} baseline for {commit}",
    ) as gpu:
        env = environment(gpu.hardware) | tools
        return _run(args, started, commit, env, baseline_path(env), gpu)


def _run(args, started, commit, env, path, gpu):
    manifest = path / "baseline.json"
    binaries = (args.binaries or Path("output/benchmarks/bin")).resolve()
    with TemporaryDirectory(prefix="sengi-changed-") as directory:
        staging = Path(directory)
        case_id = args.inspect if args.inspect is not None else args.experiment
        focused = None
        if case_id is not None:
            location = record_path(suite_env=env)
            folder, focused = _inspect_case(
                location,
                case_id,
                args.arithmetic,
                binaries,
                staging,
                gpu,
                args.prepare_gpu,
            )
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
                with budget(path, BASELINE_LIMIT):
                    missing = recording.record(
                        path,
                        commit,
                        env,
                        binaries,
                        staging,
                        gpu=gpu,
                        prepare_gpu=args.prepare_gpu,
                        stored=manifest.exists(),
                        arithmetic=args.arithmetic,
                    )
            print(f"Baseline command wall time {monotonic() - started:.2f} s")
            return int(bool(missing))
        if not manifest.is_file():
            raise ValueError(
                f"{args.arithmetic} baseline {commit} is missing; use changed --record-baseline --base {commit} --arithmetic {args.arithmetic}"
            )
        base = read_record(manifest)
        if base["codegen"].get("arithmetic") != args.arithmetic:
            raise ValueError(
                f"baseline must declare {args.arithmetic} arithmetic: {manifest}"
            )
        if base["schema"] != recording.SCHEMA:
            raise ValueError(
                f"baseline format changed; re-record {commit} from a main worktree"
            )
        if base["commit"] != commit or base["environment"] != env:
            raise ValueError(
                f"baseline does not match the commit, GPU UUID and environment: {manifest}"
            )
        if (
            not args.codegen_only
            and base.get("control_launches") != recording.control_launches()
        ):
            raise ValueError(
                f"baseline GPU controls use an old graph size; re-record {commit} from a main worktree"
            )
        runs = 1 if args.experiment is not None else RUNS_REQUIRED
        suffix = (
            f"codegen-{args.arithmetic}"
            if args.codegen_only
            else f"runs-{runs}-{args.arithmetic}"
        )
        if args.experiment is not None:
            suffix += f"-case-{digest(args.experiment)}"
        if args.force_drift:
            suffix += "-forced-drift"
        if base["validation_identity"] != recording.validation_identity():
            raise ValueError("baseline validation changed, re-record before acceptance")
        if args.binaries is None:
            binaries = Path(base["binaries"])
        plan = base["codegen"]["plan"]
        if (
            plan.keys() != base["cases"].keys()
            or base["builds"].keys() != recording.build_plan(plan).keys()
        ):
            raise ValueError("incomplete baseline")
        identities = discovery.reference_identities(plan, binaries, TOOL_ROOT)
        for cid, entry in plan.items():
            refs = base["cases"][cid]["references"]
            if set(refs) != set(entry["references"]) or any(
                ref.get("identity")
                != discovery.reference_identity(name, entry, identities)
                or not ref.get("identity")
                or not ref.get("output_sha256")
                for name, ref in refs.items()
            ):
                raise ValueError(
                    f"missing or changed reference for {cid}, re-record the baseline"
                )
        state = record_path(suite_env=env) / "changed" / commit / file_hash(manifest)
        if focused is not None and state.parents[3].name != location.parent.name:
            raise ValueError("the candidate tree changed after inspection")
        state.mkdir(parents=True, exist_ok=True)
        with (state / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _compare(
                args,
                base,
                env,
                binaries,
                staging,
                started,
                state,
                suffix,
                gpu=gpu,
                focused=focused,
            )


def _compare(
    args, base, env, binaries, staging, started, state, suffix, *, gpu, focused=None
):
    commit = base["commit"]
    source_tree = state.parents[3].name
    ledger = state / suffix
    report = ledger / "changed.json"
    checkpoints = ledger / "checkpoints"
    previous = read_record(report) if report.exists() and not args.force_drift else None
    if previous and (
        previous["tree"] != source_tree
        or previous["base"] != commit
        or previous["arithmetic"] != args.arithmetic
        or previous["environment"] != env
    ):
        raise ValueError("stale comparison record")
    if previous and previous["summary"]["exit_status"] != INCONCLUSIVE:
        print(f"Reusing {ledger}")
        regression.show(previous)
        if args.output:
            regression.report(args.output, previous)
        return previous["summary"]["exit_status"]

    codegen_file = state / f"codegen-{args.arithmetic}.json"
    if focused is not None:
        current = focused
        codegen_seconds = focused["inspection_seconds"]
    elif codegen_file.is_file():
        current = read_record(codegen_file)
        codegen_seconds = 0.0
    else:
        current = processes.codegen(
            {"binaries": str(binaries), "arithmetic": args.arithmetic},
            ROOT,
            staging,
            gpu,
            args.prepare_gpu,
        )
        if tree_hash() != source_tree:
            raise ValueError("the candidate tree changed during code generation")
        save_record(codegen_file, current)
        codegen_seconds = current["wall_seconds"]
    if (
        current["hardware"]["cuda_toolkit"]
        != base["codegen"]["hardware"]["cuda_toolkit"]
    ):
        raise ValueError("the candidate Warp CUDA toolkit differs from the baseline")
    comparison = base["codegen"]
    if focused is not None:
        comparison = {
            "kernels": {
                k: v
                for k, v in comparison["kernels"].items()
                if k in current["kernels"]
            }
        }
    changes = regression.changes(comparison, current)
    plan = current["plan"]
    if (
        focused is None
        and not args.codegen_only
        and plan.keys() != base["cases"].keys()
    ):
        raise ValueError("benchmark matrix changed, establish a matching baseline")
    if args.codegen_only:
        in_scope = {
            cid: plan[cid]
            for cid, kernel in current["cases"].items()
            if kernel in changes or comparison["plan"].get(cid) != plan[cid]
        }
    else:
        fixtures = processes.worker(
            "fixtures",
            {"cases": plan, "binaries": str(binaries), "arithmetic": args.arithmetic},
            ROOT,
            staging,
            gpu=gpu,
        )
        in_scope, _ = discovery.case_scope(base, current, fixtures["cases"])
        expected_inputs = fixtures["cases"]
        if args.experiment is None:
            in_scope = acceptance_scope(in_scope)
    builds = (
        recording.build_plan(plan)
        if not args.codegen_only and args.experiment is None
        else {}
    )
    if args.experiment is not None:
        cid = args.experiment
        if cid not in in_scope:
            raise ValueError(
                "experiment case is absent from the changed scope; inspect changed.json"
            )
        in_scope = {cid: in_scope[cid]}
        # Baselines record aggregate worker time, including fixture setup. An
        # incremental record with no timed cases supplies no per-case estimate.
        estimated = base["wall_seconds"].get("control check", 0.0)
        if base["retimed_cases"]:
            estimated += base["timing_wall_seconds"] / (
                RUNS_REQUIRED * base["retimed_cases"]
            )
        row = base["cases"].get(cid)
        if row:
            estimated = max(estimated, 5 * row["median_ms"] * row["launches"] / 1000)
        print(
            f"Experiment {cid} {in_scope[cid]['case']}, estimated {estimated:.1f} s "
            "(baseline approximation), budget 300 s",
            flush=True,
        )
    phases = {"codegen": codegen_seconds}
    attempts = []
    rows = []
    timing_runs = []
    issues = []
    if (in_scope or builds) and not args.codegen_only:
        recording.preflight_storage(ledger, in_scope)
        launches = {cid: row["launches"] for cid, row in base["cases"].items()}
        references = {
            cid: base["cases"][cid]["references"]
            for cid in in_scope
            if cid in base["cases"]
        }
        baseline_cases = base["cases"]
        phase = monotonic()
        retry = checkpoints / "retry.json"
        if retry.exists():
            attempts.append(read_record(retry, context=str(ledger)))
        for attempt in range(len(attempts), 2):
            timing_runs, issues = processes.timings(
                ROOT,
                staging,
                in_scope,
                binaries,
                1 if args.experiment is not None else RUNS_REQUIRED,
                gpu=gpu,
                anchor=base["controls"],
                checkpoints=checkpoints / str(attempt),
                budget_root=ledger,
                baseline_cases=baseline_cases,
                expected_inputs={cid: expected_inputs[cid] for cid in in_scope},
                builds=builds,
                references=references,
                launches=launches,
                warm_retry=bool(attempt),
                arithmetic=args.arithmetic,
            )
            if args.force_drift:
                issues.append({"forced": True})
            attempts.append(
                {
                    "controls": [run["controls"] for run in timing_runs],
                    "drift": issues,
                }
            )
            if not issues:
                break
            if not attempt:
                with budget(ledger, BASELINE_LIMIT):
                    save_record(retry, attempts[0], context=str(ledger))
            rejected = checkpoints / str(attempt)
            if rejected.exists():
                shutil.rmtree(rejected)
            print(
                f"Control drift {issues}."
                + ("" if attempt else " Retrying after GPU warm-up."),
                flush=True,
            )
        phases["candidate timing"] = monotonic() - phase
        if not issues:
            rows = [
                regression.row(
                    entry["case"],
                    [run["cases"][cid] for run in timing_runs],
                    base["cases"].get(cid),
                )
                for cid, entry in in_scope.items()
            ]
    build_rows = []
    if not issues and timing_runs:
        for run in timing_runs:
            digests = {cid: row["output_sha256"] for cid, row in run["cases"].items()}
            digests.update(
                {
                    cid + "-original": row["original_sha256"]
                    for cid, row in run["cases"].items()
                    if "original_sha256" in row
                }
            )
            recording.verify_orders(in_scope, digests, base)
        for key in builds:
            old = base["builds"][key]
            values = [run["builds"][key] for run in timing_runs]
            if any(row["geometry_sha256"] != old["geometry_sha256"] for row in values):
                raise ValueError(f"build fixture changed for {key}")
            candidate = regression.milliseconds(values)
            build_rows.append(
                dict(
                    candidate,
                    fixture=old["fixture"],
                    base_median_ms=old["median_ms"],
                    verdict=regression.verdict(old, candidate),
                )
            )
    failed = any(
        row["verdict"] == "regression" or row["validation"] in INVALID_OUTPUTS
        for row in rows
    )
    failed |= any(row["verdict"] == "regression" for row in build_rows)
    status = INCONCLUSIVE if issues else int(failed)
    if tree_hash() != source_tree:
        raise ValueError("the candidate tree changed during measurement")
    record = {
        "tree": source_tree,
        "arithmetic": args.arithmetic,
        "summary": {
            "changed_kernels": len(changes),
            "scoped_cases": len(in_scope),
            "exit_status": status,
        },
        "base": commit,
        "candidate": git("rev-parse", "HEAD"),
        "dirty": source_tree != git("rev-parse", "HEAD^{tree}"),
        "environment": env,
        "changes": changes,
        "scope": in_scope,
        "rows": rows,
        "timing_attempts": attempts,
        "builds": build_rows,
        "wall_seconds": phases | {"total": monotonic() - started},
    }
    with budget(ledger, BASELINE_LIMIT):
        regression.report(ledger, record)
    if checkpoints.exists():
        shutil.rmtree(checkpoints)
    if args.output:
        regression.report(args.output, record)
    regression.show(record)
    print(f"Recorded {ledger}")
    return status
