"""Workers for GPU 1 code generation and independent GPU 0 timing runs."""

import json
import sys
from pathlib import Path
from collections import defaultdict
from statistics import median

import numpy as np

from benchmarks import runner
from benchmarks.adapters import native, sengi, warp
from benchmarks.controls import measure_controls, preload
from benchmarks.execution import FIXTURE_KEYS, INDEX_KEYS, INVALID_OUTPUTS, Timing, control_drift
from benchmarks.results import array_digest, load_arrays, store_arrays, write_json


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


def fixture_digests(plan, options):
    import jax
    import warp as wp

    result = {}
    device = wp.get_device(options.device)
    with wp.ScopedDevice(device), jax.default_device(wp.device_to_jax(device)):
        for _, geometry, geometry_sha, jobs in grouped_fixtures(plan):
            index, _ = sengi.prepare(geometry, builder=options.builder, leaf_size=options.leaf_size)
            index_sha = sengi.index_digest(index)
            for job in jobs:
                result[job.key] = {
                    "geometry_sha256": geometry_sha,
                    "input_sha256": array_digest(job.inputs),
                    "index_sha256": index_sha,
                }
    return result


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
    if config["warm_retry"]:
        for _ in range(4):
            measure_controls(options)
    controls = controls_run(options)["controls"]
    issues = control_drift(controls, config["control_anchor"]) if config["control_anchor"] else []
    result = {"cases": {}, "controls": controls, "drift": issues, "reference_errors": {}}
    if issues:
        return result

    recording = config["recording"]
    reference_root = Path(config["reference_root"]) if recording else None
    references = config["references"]
    for fixture, geometry, geometry_sha, jobs in grouped_fixtures(config["cases"]):
        refresh = defaultdict(list)
        fixtures = {}
        for job in jobs:
            cid = job.key
            fixtures[cid] = {"geometry_sha256": geometry_sha, "input_sha256": array_digest(job.inputs)}
            for name in config["refresh_references"].get(cid, ()):
                refresh[name].append(job)
        print(f"{fixture[0]}/{fixture[1]}: {len(jobs)} Sengi cases, "
              f"{sum(map(len, refresh.values()))} reference cases", flush=True)
        measured = {}
        for name, pending in refresh.items():
            ready = []
            for job in pending:
                missing = native.available(name, job.case, geometry.primitive, options) if name != "warp" else None
                if missing:
                    measured.setdefault(job.key, {})[name] = {"status": "missing", "reason": missing}
                else:
                    ready.append(job)
            if not ready:
                continue
            try:
                stream = (warp.execute(geometry, ready, options) if name == "warp"
                          else native.execute(name, geometry, ready, options))
                for job, outputs, samples, metadata in stream:
                    status, detail, _ = runner.check_answers(job, geometry, outputs, None, name, None)
                    if status in INVALID_OUTPUTS:
                        raise ValueError(f"{name} contract fails for {job.key}: {detail}")
                    row = sample_record(samples, metadata)
                    row["outputs"] = store_arrays(reference_root, outputs)
                    row["output_sha256"] = row["outputs"]
                    row["array_root"] = str(reference_root)
                    measured.setdefault(job.key, {})[name] = row
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"{fixture[:2]} {name}: {exc}", flush=True)
                result["reference_errors"][name] = str(exc)
        if result["reference_errors"]:
            return result

        for job, outputs, samples, metadata in sengi.execute(
            geometry, jobs, options, launches=config["launches"], record_clocks=True,
            record_index=recording,
        ):
            cid = job.key
            row = sample_record(samples, metadata)
            row.update(fixtures[cid], output_sha256=array_digest(outputs))
            refs = references.get(cid, {}) | measured.get(cid, {})
            if recording:
                row["index_sha256"] = metadata["index_sha256"]
                expected = config["expected_inputs"].get(cid)
                if expected and any(row[key] != expected[key] for key in INDEX_KEYS):
                    raise ValueError(f"baseline prepared fixture changed while recording case {cid}")
                row.update(validate_outputs(config, geometry, job, outputs, row, refs))
                if row["validation"] in INVALID_OUTPUTS:
                    raise ValueError(f"baseline answer fails validation for case {cid}: {row}")
                if config["save_outputs"]:
                    row["outputs"] = store_arrays(reference_root, outputs)
                    row["references"] = measured.get(cid, {})
            else:
                row.update(validate_outputs(config, geometry, job, outputs, row, refs))
            result["cases"][cid] = row
    return result


def validate_outputs(config, geometry, job, outputs, row, references):
    base = config["baseline_cases"].get(job.key)
    if base and any(row[key] != base[key] for key in FIXTURE_KEYS):
        return {"validation": "fixture changed"}
    checks = {}
    for name, ref in references.items():
        if "outputs" not in ref:
            continue
        expected = load_arrays(Path(ref["array_root"]), ref["outputs"])
        status, detail, reason = runner.check_answers(job, geometry, expected, outputs, name, "sengi")
        if status == "xpass":
            reason = f"Remove expected-mismatch entry ({job.key}, {name}): {reason}"
        checks[name] = {"status": status, "detail": detail, "reason": reason}
    status, detail, _ = runner.check_answers(job, geometry, outputs, None, "sengi", None)
    statuses = {check["status"] for check in checks.values()}
    if not statuses.isdisjoint({"mismatch", "failed"}) or status in INVALID_OUTPUTS:
        status = "mismatch"
    elif "xpass" in statuses:
        status = "xpass"
    elif base and row["output_sha256"] in base["output_sha256"]:
        status = "identical"
    elif statuses & {"pass", "xfail", "sample support"}:
        status = "reference validated"
    elif base:
        status = "unverified change"
    elif not config["recording"] and status == "unchecked":
        status = "new case"
    return {"validation": status, "detail": detail, "checks": checks}


def main():
    mode, raw_config, raw_output = sys.argv[1:]
    config = json.loads(Path(raw_config).read_text())
    options = Timing(repeats=5, warmups=3, binaries=Path(config["binaries"]),
                     arithmetic=config.get("arithmetic", "fp32"))
    if mode == "codegen":
        from types import SimpleNamespace
        from benchmarks.codegen import fingerprints

        args = SimpleNamespace(
            suite="full", order=None, adapter=runner.ADAPTERS, assets=Path.cwd() / "asset", params={},
            **dict.fromkeys(("mesh", "size", "query", "workload", "count", "seed", "metric")),
        )
        jobs = runner.plan(args)
        case_id = config.get("case_id")
        if case_id is not None:
            if case_id not in jobs or jobs[case_id][3]["sengi"]:
                raise ValueError(f"unknown or unsupported suite case {case_id}")
            jobs = {case_id: jobs[case_id]}
        result = fingerprints(jobs, options, report_cubin=case_id is not None)
        if case_id is None:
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
        result["arithmetic"] = options.arithmetic
    elif mode == "fixtures":
        result = {"cases": fixture_digests(config["cases"], options)}
    elif mode == "controls":
        result = {"runs": [controls_run(options) for _ in range(config["runs"])]}
    else:
        result = execute(config, options)
    write_json(Path(raw_output), result)


if __name__ == "__main__":
    main()
