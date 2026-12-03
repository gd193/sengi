"""Workers for GPU 1 code generation and independent GPU 0 timing runs."""

import json
import sys
from pathlib import Path
from collections import defaultdict
from statistics import median
from time import monotonic

import numpy as np

from benchmarks import runner
from benchmarks.adapters import native, sengi, warp
from benchmarks.controls import measure_controls, preload
from benchmarks.execution import Timing
from benchmarks.results import array_digest, store_arrays, write_json


def sample_record(samples, metadata):
    if not np.all(np.isfinite(samples) & (np.asarray(samples) > 0)):
        raise ValueError(f"invalid timing samples {samples}")
    return {"median_ms": median(samples), "samples_ms": samples, "metadata": metadata}


def execute(config, options):
    started = monotonic()
    controls = measure_controls(options)
    print(
        "Controls " + ", ".join(
            f"{name} {median(row['samples_ms']):.6f} ms, SM {row['sm_clock_mhz']} MHz"
            for name, row in controls.items()
        ), flush=True,
    )
    groups = defaultdict(list)
    for cid, entry in config["cases"].items():
        case = runner.cases.Case(**entry["case"])
        groups[runner.fixture_key(case)].append((cid, case, entry["references"]))
    result = {}
    ref_errors = {}
    for fixture, records in groups.items():
        geometry = runner.load_fixture(fixture, root=Path.cwd() / 'asset')
        geometry_sha = array_digest(geometry.arrays)
        print(f"{fixture[0]}/{fixture[1]}: {len(records)} Sengi cases", flush=True)
        keep = config["array_geometries"] is None or fixture[0] in config["array_geometries"]
        jobs = list(runner.make_jobs({cid: case for cid, case, _ in records}, geometry))
        for job, outputs, samples, metadata in sengi.execute(
            geometry, jobs, options, launches=config["launches"], record_clocks=True,
        ):
            row = sample_record(samples, metadata)
            row.update(
                geometry_sha256=geometry_sha,
                input_sha256=array_digest(job.inputs),
                output_sha256=array_digest(outputs),
            )
            if config["reference_root"]:
                row["validation"], _, _ = runner.check_answers(job, geometry, outputs, None, "sengi", None)
                row["references"] = {}
                if keep:
                    row["outputs"] = store_arrays(config["reference_root"], outputs)
            elif config["baseline_root"]:
                row.update(validate_candidate(config, geometry, job, outputs, row))
            result[job.key] = row
        if not config["reference_root"]:
            continue
        jobs_by_id = {job.key: job for job in jobs}
        by_reference = defaultdict(list)
        for cid, _, names in records:
            for name in names:
                by_reference[name].append(jobs_by_id[cid])
        for name, pending in by_reference.items():
            ready = []
            for job in pending:
                missing = native.available(name, job.case, geometry.primitive, options) if name != "warp" else None
                if missing:
                    result[job.key]["references"][name] = {"status": "missing", "reason": missing}
                else:
                    ready.append(job)
            if not ready:
                continue
            try:
                stream = (warp.execute(geometry, ready, options) if name == "warp"
                          else native.execute(name, geometry, ready, options))
                for job, outputs, samples, metadata in stream:
                    row = sample_record(samples, metadata)
                    row["output_sha256"] = array_digest(outputs)
                    if keep:
                        row["outputs"] = store_arrays(config["reference_root"], outputs)
                    result[job.key]["references"][name] = row
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"{fixture[:2]} {name}: {exc}", flush=True)
                ref_errors[name] = str(exc)
    return {"cases": result, "controls": controls, "reference_errors": ref_errors,
            "seconds": monotonic() - started}


def validate_candidate(config, geometry, job, outputs, row):
    from benchmarks.results import load_arrays

    base = config["baseline_cases"].get(job.key)
    if base is None:
        status, detail, _ = runner.check_answers(job, geometry, outputs, None, "sengi", None)
        return {"validation": status if status != "unchecked" else "new case", "detail": detail}
    if any(row[key] != base[key] for key in ("geometry_sha256", "input_sha256")):
        return {"validation": "fixture changed"}
    if row["output_sha256"] in base["output_sha256"]:
        return {"validation": "identical"}
    checks = {}
    for name, ref in base["references"].items():
        if "outputs" not in ref:
            continue
        expected = load_arrays(config["baseline_root"], ref["outputs"])
        status, detail, reason = runner.check_answers(job, geometry, expected, outputs, name, "sengi")
        checks[name] = {"status": status, "detail": detail, "reason": reason}
    status, detail, _ = runner.check_answers(job, geometry, outputs, None, "sengi", None)
    statuses = {check["status"] for check in checks.values()}
    if status in {"mismatch", "failed"} or statuses & {"mismatch", "failed"}:
        status = "mismatch"
    elif statuses & {"pass", "xfail", "xpass", "sample support"}:
        status = "reference validated"
    else:
        status = "unverified change"
    return {"validation": status, "detail": detail, "checks": checks}


def main():
    mode, raw_config, raw_output = sys.argv[1:]
    config = json.loads(Path(raw_config).read_text())
    options = Timing(repeats=5, warmups=3, binaries=Path(config["binaries"]))
    if mode == "codegen":
        from types import SimpleNamespace
        from benchmarks.codegen import fingerprints

        args = SimpleNamespace(
            suite="full", adapter=runner.ADAPTERS, assets=Path.cwd() / "asset", params={},
            **dict.fromkeys(("mesh", "size", "query", "workload", "count", "seed", "metric")),
        )
        jobs = runner.plan(args)
        result = fingerprints(jobs, options)
        preload(options.device)
        if config.get("preload_references"):
            warp.preload(options.device)
        result["plan"] = {
            cid: {"case": vars(case), "references": [name for name, reason in adapters.items()
                                                    if name != "sengi" and not reason]}
            for cid, (case, _, _, adapters) in jobs.items() if not adapters["sengi"]
        }
        result["hardware"] = runner.hardware(options.device)
    else:
        if config["reference_root"]:
            config["reference_root"] = Path(config["reference_root"])
        if config["baseline_root"]:
            config["baseline_root"] = Path(config["baseline_root"])
        result = execute(config, options)
    write_json(Path(raw_output), result)


if __name__ == "__main__":
    main()
