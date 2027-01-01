"""List, run and compare Sengi query benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

from benchmarks.execution import Timing, selected_suite
from benchmarks.results import write_report


def words(text):
    return [item for item in text.split(",") if item]


def gpu_selector(text):
    if text.isdecimal() or text.startswith("GPU-"):
        return text
    raise argparse.ArgumentTypeError("expected a physical GPU index or GPU UUID")


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parameter(text):
    try:
        name, value = text.split("=", 1)
        return name, json.loads(value)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("use name=JSON-value") from exc


def main(argv=None, *, started=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["build"]:
        from benchmarks.references.build import build

        return build(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="compile external benchmark adapters")
    query = commands.add_parser(
        "list", help="list suites, geometry and queries, or show the planned matrix"
    )
    query.add_argument("--coverage", action="store_true")
    run = commands.add_parser("run", help="validate and time the selected cases")
    run.add_argument("--output", type=Path)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--cache", type=Path)
    run.add_argument("--binaries", type=Path, default=Path("output/benchmarks/bin"))
    run.add_argument("--builder", choices=["sah", "lbvh"], default=Timing.builder)
    run.add_argument("--leaf-size", type=positive, default=Timing.leaf_size)
    run.add_argument(
        "--reference-leaf-size", type=positive, default=4, help="cuBQL leaf size"
    )
    run.add_argument("--block-dim", type=positive)
    run.add_argument("--launches", type=positive)
    run.add_argument(
        "--repeats",
        type=positive,
        default=None,
        help="timed samples (5 for mesh sweeps, 3 for other suites)",
    )
    run.add_argument("--warmups", type=positive)
    for cmd in (query, run):
        cmd.add_argument("--suite")
        cmd.add_argument(
            "--order",
            choices=("morton", "original", "presorted"),
            help="mesh order: Morton end-to-end (default for mesh sweeps), "
            "original, or presorted kernel diagnostic (Sengi and Warp)",
        )
        cmd.add_argument("--assets", type=Path)
        for flag in ("mesh", "size", "query", "adapter", "workload", "metric"):
            cmd.add_argument("--" + flag, type=words, help="comma-separated selections")
        cmd.add_argument("--count", type=lambda v: [positive(n) for n in words(v)])
        cmd.add_argument("--seed", type=lambda v: [int(n) for n in words(v)])
        cmd.add_argument(
            "--param", type=parameter, action="append", default=[], metavar="NAME=VALUE"
        )
    replay = commands.add_parser(
        "replay", help="compare Sengi with saved Sengi outputs and restored Morton order"
    )
    replay.add_argument("--snapshot", type=Path)
    replay.add_argument("--slow", action="store_true")
    replay.add_argument("--query", type=words, help="comma-separated query names")
    report = commands.add_parser(
        "report", help="write one run summary or compare a baseline and candidate"
    )
    report.add_argument(
        "--fp32-only",
        action="store_true",
        help="only include measurements with audited float32 internal arithmetic",
    )
    report.add_argument("runs", nargs="+", type=Path)
    report.add_argument("--output", type=Path)
    changed = commands.add_parser(
        "changed", help="time cases with changed kernels, inputs or packed indexes"
    )
    mode = changed.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record-baseline", action="store_true")
    mode.add_argument("--codegen-only", action="store_true")
    mode.add_argument(
        "--inspect", metavar="CASE_ID", help="inspect one bound specialization"
    )
    changed.add_argument("--base")
    changed.add_argument(
        "--prepare-gpu",
        metavar="INDEX_OR_UUID",
        type=gpu_selector,
        help="use a compatible visible GPU for code generation",
    )
    mode.add_argument(
        "--experiment",
        metavar="CASE_ID",
        help="time one changed case once, within five minutes",
    )
    mode.add_argument(
        "--acceptance",
        action="store_true",
        help="check the changed cases in three independent timing runs",
    )
    changed.add_argument("--binaries", type=Path)
    changed.add_argument("--output", type=Path)
    changed.add_argument("--force-drift", action="store_true", help=argparse.SUPPRESS)
    for cmd in (run, changed):
        cmd.add_argument(
            "--arithmetic", choices=("fp32", "cfp32"), default=Timing.arithmetic
        )
    ops = commands.add_parser(
        "ops", help="measure native FP32 and compensated FP32 operations"
    )
    ops.add_argument("--output", type=Path, required=True)
    ops.add_argument("--select", type=words, help="comma-separated operation names")
    ops.add_argument("--codegen-only", action="store_true")
    ops.add_argument("--launches", type=positive, default=3)
    ops.add_argument("--repeats", type=positive, default=9)
    ops.add_argument("--warmups", type=positive, default=2)
    sort = commands.add_parser(
        "sort", help="measure stable GPU sort-to-permutation throughput"
    )
    sort.add_argument("--output", type=Path, required=True)
    sort.add_argument("--launches", type=positive, default=Timing.launches)
    sort.add_argument("--repeats", type=positive, default=9)
    sort.add_argument("--warmups", type=positive, default=Timing.warmups)
    commands.add_parser("ledger", help="look up work recorded for the current tree")
    for cmd in (run, replay, changed, ops, sort):
        cmd.add_argument(
            "--gpu",
            metavar="INDEX_OR_UUID",
            type=gpu_selector,
            help="physical nvidia-smi index or UUID within CUDA visibility (default: automatic)",
        )
    args = parser.parse_args(argv)
    if args.command == "run":
        mesh_timing = selected_suite(args) in ("mesh", "baseline", "boundary")
        args.repeats = args.repeats or (5 if mesh_timing else Timing.repeats)
        args.warmups = args.warmups or (3 if mesh_timing else Timing.warmups)
        args.calibrate = mesh_timing and args.launches is None
        args.launches = args.launches or Timing.launches
    full_suite = args.command == "run" and selected_suite(args) == "full"
    experiment = args.command == "changed" and args.experiment is not None
    if started is not None and (full_suite or experiment):
        budget = 300 if experiment else 1200
        # Reserve ten seconds to terminate the process group before the deadline.
        remaining = started + budget - monotonic() - 10
        if remaining <= 0:
            parser.exit(124, "Benchmark deadline reached during startup.\n")
        os.execvp(
            "timeout",
            [
                "timeout",
                "--signal=TERM",
                "--kill-after=10s",
                "--verbose",
                f"{remaining:.3f}s",
                sys.executable,
                "-m",
                "benchmarks.cli",
                *argv,
            ],
        )
    try:
        if args.command == "changed":
            from benchmarks.changed import main as changed_main

            return changed_main(args)
        if args.command == "ledger":
            from benchmarks.ledger import lookup

            return lookup()
        if args.command == "report":
            if len(args.runs) > 2:
                parser.error("report takes one or two run directories")
            path = args.output or args.runs[-1] / (
                "summary.csv" if len(args.runs) == 1 else "comparison.csv"
            )
            if args.fp32_only and args.output is None:
                path = path.with_stem(path.stem + "-fp32")
            records = write_report(args.runs, path, fp32_only=args.fp32_only)
            print(f"{len(records)} executions: {path}")
            return 0
        if args.command == "list":
            return _queries(args, parser)
        from benchmarks.gpu import cache_defaults, selected_device

        cache_defaults()
        if args.command == "run" and args.output is None:
            from benchmarks.storage import default_output

            args.output = default_output(selected_suite(args))
        if args.command == "run" and args.resume and args.gpu is None:
            from benchmarks.storage import read_record

            saved = args.output / "run.json"
            if saved.is_file():
                args.gpu = read_record(saved)["hardware"].get("uuid")
        with selected_device(args.gpu) as hardware:
            if args.command == "ops":
                from benchmarks.ops import run as run_ops

                return run_ops(args, hardware)
            if args.command == "sort":
                from benchmarks.sort import run as run_sort

                return run_sort(args, hardware)
            if args.command == "replay":
                from benchmarks.replay import run as replay_snapshot

                return replay_snapshot(args)
            return _queries(args, parser, hardware)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


def _queries(args, parser, hardware=None):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from benchmarks import assets, cases, performance, planner, workloads

    if args.suite and args.suite not in workloads.SUITES:
        parser.error(
            f"unknown suite {args.suite}; available: {', '.join(workloads.SUITES)}"
        )
    args.params = dict(args.param)
    if args.command == "list" and not args.coverage:
        for name, asset in assets.discover_assets(args.assets).items():
            print(name, ", ".join(asset.variants))
        print("Built-in geometry:", ", ".join(workloads.BUILTINS))
        print("Queries:", ", ".join(cases.CATALOG))
        print("Suites:", ", ".join(workloads.SUITES))
        print("Adapters:", ", ".join(planner.ADAPTERS))
        return 0
    jobs = planner.plan(args)
    if args.command == "list":
        for cid, (case, _, _, support) in jobs.items():
            print(
                cid,
                case.geometry,
                case.size,
                case.query,
                case.metric,
                case.workload,
                case.batch_size,
                case.order,
                " | ".join(
                    name + (f" (unsupported: {reason})" if reason else "")
                    for name, reason in support.items()
                ),
            )
        return 0
    return performance.run(args, jobs, hardware)


if __name__ == "__main__":
    import signal

    def terminate(signum, frame):
        print(
            "Benchmark interrupted by SIGTERM. Completed results are on disk.",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
