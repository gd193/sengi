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


def grouped_fixtures(plan):
    groups = defaultdict(dict)
    for cid, entry in plan.items():
        case = runner.cases.Case(**entry["case"])
        groups[runner.fixture_key(case)][cid] = case
    for fixture, cases in groups.items():
        geometry = runner.load_fixture(fixture, root=Path.cwd() / "asset")
        geometry_sha = array_digest(geometry.arrays)
        jobs = list(runner.make_jobs(cases, geometry))
        yield fixture, geometry, geometry_sha, jobs


def fixture_digests(plan):
    return {
        job.key: {"geometry_sha256": geometry_sha, "input_sha256": array_digest(job.inputs)}
        for _, _, geometry_sha, jobs in grouped_fixtures(plan)
        for job in jobs
    }


def controls_run(options):
    controls = measure_controls(options)
    print(
        "Controls " + ", ".join(
            f"{name} {median(row['samples_ms']):.6f} ms, SM {row['sm_clock_mhz']} MHz"
            for name, row in controls.items()
        ), flush=True,
    )
    return {"controls": controls}


def execute(config, options):
    started = monotonic()
    controls = controls_run(options)["controls"]
    plan = config["cases"]
    reference_cases = config["reference_cases"]
    sengi_cases = config["sengi_cases"]
    result = {}
    ref_errors = {}
    for fixture, geometry, geometry_sha, jobs in grouped_fixtures(plan):
        sengi_jobs = []
        by_reference = defaultdict(list)
        fixtures = {}
        for job in jobs:
            cid = job.key
            identity = {"geometry_sha256": geometry_sha, "input_sha256": array_digest(job.inputs)}
            if cid in config["expected_inputs"] and identity != config["expected_inputs"][cid]:
                raise ValueError(f"baseline workload changed while recording case {cid}")
            fixtures[cid] = identity
            if sengi_cases is None or cid in sengi_cases:
                sengi_jobs.append(job)
            for name in reference_cases.get(cid, ()):
                by_reference[name].append(job)
        print(f"{fixture[0]}/{fixture[1]}: {len(sengi_jobs)} Sengi cases, "
              f"{sum(map(len, by_reference.values()))} reference cases", flush=True)
        keep = config["array_geometries"] is None or fixture[0] in config["array_geometries"]
        for job, outputs, samples, metadata in sengi.execute(
            geometry, sengi_jobs, options, launches=config["launches"], record_clocks=True,
        ):
            row = sample_record(samples, metadata)
            row.update(fixtures[job.key], output_sha256=array_digest(outputs))
            if config["reference_root"]:
                row["validation"], _, _ = runner.check_answers(job, geometry, outputs, None, "sengi", None)
                if keep:
                    row["outputs"] = store_arrays(config["reference_root"], outputs)
            elif config["baseline_root"]:
                row.update(validate_candidate(config, geometry, job, outputs, row))
            result[job.key] = row
        for cid in reference_cases.keys() & fixtures.keys():
            result.setdefault(cid, fixtures[cid])["references"] = {}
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
            cid: {"case": vars(case), "primitive": primitive,
                  "references": [name for name, reason in adapters.items()
                                 if name != "sengi" and not reason]}
            for cid, (case, primitive, _, adapters) in jobs.items() if not adapters["sengi"]
        }
        result["hardware"] = runner.hardware(options.device)
    elif mode == "fixtures":
        result = {"cases": fixture_digests(config["cases"])}
    elif mode == "controls":
        result = {"runs": [controls_run(options) for _ in range(config["runs"])]}
    else:
        if config["reference_root"]:
            config["reference_root"] = Path(config["reference_root"])
        if config["baseline_root"]:
            config["baseline_root"] = Path(config["baseline_root"])
        result = execute(config, options)
    write_json(Path(raw_output), result)


if __name__ == "__main__":
    main()
