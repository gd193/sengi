"""Isolated CUDA workers for preparation, controls and independent timing runs."""

import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median

from benchmarks import planner, runner
from benchmarks.adapters import native, sengi, warp
from benchmarks.cases import Case
from benchmarks.controls import measure_controls, preload
from benchmarks.execution import (
    FIXTURE_KEYS,
    INVALID_OUTPUTS,
    TIMING_SCOPES,
    Timing,
    adapter_results,
    control_drift,
)
from benchmarks.gpu import verify_device
from benchmarks.queries.validation import carried_dispute
from benchmarks.results import array_digest, digest, file_hash, write_json
from benchmarks.storage import (
    BASELINE_LIMIT,
    budget,
    preflight,
    read_record,
    save_record,
)


def ordering_identity():
    """Track ordering code that the query cubin fingerprint cannot see."""
    from sengi.warp import sort

    package = Path(sort.__file__).resolve().parents[1]
    suite = Path(__file__).resolve().parent
    return digest(
        [
            file_hash(path)
            for path in (
                suite / "morton_order.py",
                suite / "timing.py",
                package / "warp/sort.py",
                package / "geometry/space.py",
                package / "util/native/morton.h",
            )
        ]
    )


def sample_record(samples, metadata, order, repeats):
    if metadata["timing_scope"] != TIMING_SCOPES[order]:
        raise ValueError(f"unexpected timing scope for {order} queries")
    runner.validate_samples(samples, metadata, repeats)
    return {"median_ms": median(samples), "samples_ms": samples, "metadata": metadata}


def grouped_fixtures(plan):
    groups = defaultdict(dict)
    for cid, entry in plan.items():
        case = Case(**entry["case"])
        groups[planner.fixture_key(case)][cid] = case
    for fixture, cases in groups.items():
        geometry = runner.load_fixture(fixture, root=Path.cwd() / "asset")
        yield fixture, geometry, array_digest(geometry.arrays), cases


def fixture_digests(plan, options):
    """Fingerprint prepared structures once per geometry, without generating large inputs."""
    import jax
    import warp as wp

    result = {}
    device = wp.get_device(options.device)
    with wp.ScopedDevice(device), jax.default_device(wp.device_to_jax(device)):
        for _, geometry, geometry_sha, cases in grouped_fixtures(plan):
            index, source = sengi.prepare(
                geometry, builder=options.builder, leaf_size=options.leaf_size
            )
            metadata = sengi.boundary_data(index, source, cases.values())
            for cid, index_sha in sengi.prepared_digests(
                index, *metadata, cases
            ).items():
                result[cid] = {
                    "geometry_sha256": geometry_sha,
                    "generator": plan[cid]["generator"],
                    "index_sha256": index_sha,
                }
    return result


def controls_run(options):
    controls = measure_controls(options)
    print(
        "Controls "
        + ", ".join(
            f"{name} {median(row['samples_ms']):.6f} ms, SM {row['sm_clock_mhz']} MHz"
            for name, row in controls.items()
        ),
        flush=True,
    )
    return {"controls": controls}


def execute(config, options):
    checkpoint = Path(config["checkpoint"])
    # The parent verifies reference identities before starting a timing pass.
    # An identical binary directory can be mounted at a different path.
    identity = digest(
        {key: value for key, value in config.items() if key != "binaries"}
    )
    control_file = checkpoint / "controls.json"
    saved = (
        read_record(control_file, context=identity) if control_file.exists() else None
    )
    result = {"cases": {}, "drift": [], "builds": {}}
    if saved is not None:
        result["controls"] = saved
        context = digest([identity, saved])
        for kind, prefix in (("cases", ""), ("builds", "build-")):
            for key in config[kind]:
                path = checkpoint / (prefix + key)
                if path.exists():
                    result[kind][key] = read_record(path, context=context)
        if all(result[k].keys() == config[k].keys() for k in ("cases", "builds")):
            return result
    pending = {
        cid: entry
        for cid, entry in config["cases"].items()
        if cid not in result["cases"]
    }
    preflight(
        Path(config["budget_root"]),
        (Case(**entry["case"]) for entry in pending.values()),
        BASELINE_LIMIT,
        device=options.device,
    )
    if config["warm_retry"]:
        for _ in range(4):
            measure_controls(options)
    controls = controls_run(options)["controls"]
    issues = (
        control_drift(controls, config["control_anchor"])
        if config["control_anchor"]
        else []
    )
    if saved is not None:
        if controls.keys() != saved.keys():
            raise ValueError("the checkpoint control set changed")
        anchor = {
            name: {"median_ms": median(row["samples_ms"])}
            for name, row in saved.items()
        }
        issues.extend(control_drift(controls, anchor))
    if issues:
        return {"cases": {}, "controls": controls, "drift": issues, "builds": {}}
    if saved is None:
        save_record(control_file, controls, context=identity)
        result["controls"] = controls
        context = digest([identity, controls])

    for fixture, geometry, geometry_sha, cases in grouped_fixtures(pending):
        print(f"{fixture[:2]}: {len(cases)} cases", flush=True)
        groups = list(planner.execution_groups(cases))
        ordered = {cid: case for group in groups for cid, case in group.items()}
        stream = adapter_results(
            "sengi",
            geometry,
            runner.make_jobs(ordered, geometry),
            options,
            launches=config["launches"],
            record_clocks=True,
            cases=cases,
        )
        prepared = {}
        for group in groups:
            for item, fresh, checks in collect_group(
                config, geometry, group, stream, options, prepared
            ):
                job, outputs, samples, metadata = item
                row = measure_case(
                    config,
                    geometry,
                    geometry_sha,
                    job,
                    options,
                    outputs,
                    samples,
                    metadata,
                    fresh,
                    checks,
                )
                save_record(checkpoint / job.key, row, context=context)
                result["cases"][job.key] = row
                del item, job, outputs
        if next(stream, None) is not None:
            raise ValueError("unexpected extra Sengi answer")
        del prepared
    for key, entry in config["builds"].items():
        if key in result["builds"]:
            continue
        fixture = planner.fixture_key(Case(**entry["case"]))
        geometry = runner.load_fixture(fixture, root=Path.cwd() / "asset")
        settings = {
            "builder": options.builder,
            "leaf_size": options.leaf_size,
            "cached": False,
        }
        # Exclude first-use compilation, then build directly without the SAH cache.
        sengi.prepare(geometry, metadata={}, **settings)
        metadata = {}
        sengi.prepare(geometry, metadata=metadata, **settings)
        measurement = {
            "median_ms": metadata["build_ms"],
            "fixture": fixture,
            "geometry_sha256": array_digest(geometry.arrays),
        }
        save_record(checkpoint / ("build-" + key), measurement, context=context)
        result["builds"][key] = measurement
    return result


def collect_group(config, geometry, group, stream, options, prepared):
    """Compare small batches together. Keep only one large Sengi answer live."""
    pending = {}
    requests = defaultdict(list)
    tiers = {}
    for cid in group:
        item = next(stream, None)
        if item is None or item[0].key != cid:
            raise ValueError(f"missing or out-of-order Sengi result for {cid}")
        job, metadata = item[0], item[3]
        names = config["refresh_references"].get(cid, ())
        if not names:
            yield item, {}, {}
            del item, job
            continue
        pending[cid] = item, {}, {}
        tiers[cid] = metadata["launches"]
        for name in names:
            requests[name].append(job)

    for name, jobs in requests.items():
        missing = (
            native.available(name, jobs[0].case, geometry.primitive, options)
            if name != "warp"
            else None
        )
        if missing:
            for job in jobs:
                pending[job.key][1][name] = {"status": "missing", "reason": missing}
            continue
        remaining = {job.key for job in jobs}
        for job, answers, times, timing in runner.timed_batches(
            name, geometry, jobs, options, tiers, prepared=prepared
        ):
            cid = job.key
            if cid not in remaining or timing["launches"] != tiers[cid]:
                raise ValueError(f"unexpected {name} case or launch tier for {cid}")
            remaining.remove(cid)
            item, fresh, checks = pending[cid]
            fresh[name] = dict(
                sample_record(times, timing, job.case.order, options.repeats),
                output_sha256=array_digest(answers),
            )
            checks[name] = compare(job, geometry, name, answers, item[1])
            del answers
        if remaining:
            raise ValueError(f"missing {name} measurements for {sorted(remaining)}")
    yield from pending.values()


def measure_case(
    config,
    geometry,
    geometry_sha,
    job,
    options,
    outputs,
    samples,
    metadata,
    fresh,
    checks,
):
    cid, case = job.key, job.case
    entry = config["cases"][cid]
    row = sample_record(samples, metadata, case.order, options.repeats)
    row.update(
        geometry_sha256=geometry_sha,
        input_sha256=array_digest(job.inputs),
        generator=entry["generator"],
        index_sha256=metadata["index_sha256"],
        output_sha256=array_digest(outputs),
    )
    expected = config["expected_inputs"].get(cid)
    if expected and any(row[key] != value for key, value in expected.items()):
        raise ValueError(f"prepared fixture changed while recording {cid}")

    refs = config["references"].get(cid, {})
    matched = replace(options, launches=metadata["launches"])
    row.update(
        validate_outputs(config, geometry, job, outputs, row, refs, matched, checks)
    )
    if config["recording"] and row["validation"] in INVALID_OUTPUTS:
        raise ValueError(f"baseline answer fails validation for {cid}: {row}")
    if (
        not config["recording"]
        and case.order == "morton"
        and cid + "-original" not in config["cases"]
    ):
        # An experiment can change both orderings. Compare to the current
        # kernel in input order when its output differs from main.
        base = config["baseline_cases"].get(cid)
        if not base or row["output_sha256"] not in base["checks_by_digest"]:
            original = replace(job, case=replace(case, order="original"))
            runner.reproduce("sengi", geometry, original, options, row)
            row["original_sha256"] = row["output_sha256"]
    row["references"] = fresh
    return row


def compare(job, geometry, name, answers, outputs):
    status, detail, reason = runner.check_answers(
        job, geometry, answers, outputs, name, "sengi"
    )
    if (
        detail.get("contract_failed_rows")
        or detail.get("missing_fields")
        or detail.get("wrong_batch_fields")
    ):
        status = "failed"
    return {"status": status, "detail": detail, "reason": reason}


def validate_outputs(
    config, geometry, job, outputs, row, references, options, checks=None
):
    base = config["baseline_cases"].get(job.key)
    if base and any(row[key] != base[key] for key in FIXTURE_KEYS):
        return {"validation": "fixture changed", "checks": {}}
    cached = base and base["checks_by_digest"].get(row["output_sha256"])
    if cached is not None and base:
        statuses = {check["status"] for check in cached.values()}
        if statuses & {"mismatch", "xfail"}:
            status = "carried dispute"
        elif statuses & {"pass", "sample support"}:
            status = "identical"
        else:
            status = "unchecked"
        return {"validation": status, "checks": cached}
    checks = dict(checks or {})
    for name, ref in references.items():
        if "output_sha256" not in ref:
            continue
        answers = runner.reproduce(name, geometry, job, options, ref)
        checks[name] = compare(job, geometry, name, answers, outputs)
        del answers
    status, detail, _ = runner.check_answers(
        job, geometry, outputs, None, "sengi", None, arithmetic=options.arithmetic
    )
    statuses = {check["status"] for check in checks.values()}
    if status in INVALID_OUTPUTS or "failed" in statuses:
        status = "failed"
    elif "xpass" in statuses:
        status = "xpass"
    elif statuses & {"mismatch", "xfail"}:
        status = "disputed" if config["recording"] else "mismatch"
        if base and not config["recording"]:
            previous = next(iter(base["checks_by_digest"].values()))
            if all(
                name in previous
                and carried_dispute(
                    check["status"],
                    check["detail"],
                    previous[name]["status"],
                    previous[name]["detail"],
                )
                for name, check in checks.items()
                if check["status"] in {"mismatch", "xfail"}
            ):
                status = "carried dispute"
    elif statuses & {"pass", "sample support"}:
        status = "reference validated"
    elif not config["recording"]:
        status = "unverified change"
    return {"validation": status, "detail": detail, "checks": checks}


def main():
    mode, raw_config, raw_output = sys.argv[1:]
    config = json.loads(Path(raw_config).read_text())
    verify_device(config["gpu_uuid"])
    options = Timing(
        repeats=5,
        warmups=3,
        binaries=Path(config["binaries"]),
        arithmetic=config.get("arithmetic", "fp32"),
    )
    if mode == "codegen":
        from benchmarks.codegen import fingerprints

        jobs = planner.canonical_plan("baseline", assets=Path.cwd() / "asset")
        case_id = config.get("case_id")
        if case_id is not None:
            if case_id not in jobs or jobs[case_id][3]["sengi"]:
                raise ValueError(f"unknown or unsupported suite case {case_id}")
            jobs = {case_id: jobs[case_id]}
        options.report(row[0] for row in jobs.values() if not row[3]["sengi"])
        result = fingerprints(jobs, options, report_cubin=case_id is not None)
        if case_id is None:
            preload(options.device)
        if config.get("preload_references"):
            warp.preload(options.device)
        ordering = ordering_identity()
        generator = digest(
            [
                file_hash(Path(__file__).parent / name)
                for name in ("workloads.py", "cases.py", "assets.py")
            ]
        )
        result["plan"] = {
            cid: {
                "case": vars(case),
                "primitive": primitive,
                "generator": generator,
                "ordering_sha256": ordering if case.order == "morton" else None,
                "references": [
                    name
                    for name, reason in adapters.items()
                    if name != "sengi" and not reason
                ],
            }
            for cid, (case, primitive, _, adapters) in jobs.items()
            if not adapters["sengi"]
        }
        result["hardware"] = runner.hardware(options.device)
        result["arithmetic"] = options.arithmetic
    elif mode == "fixtures":
        result = {"cases": fixture_digests(config["cases"], options)}
    elif mode == "controls":
        result = {"runs": [controls_run(options) for _ in range(config["runs"])]}
    else:
        options.report(Case(**entry["case"]) for entry in config["cases"].values())
        with budget(Path(config["budget_root"]), BASELINE_LIMIT):
            result = execute(config, options)
    write_json(Path(raw_output), result)


if __name__ == "__main__":
    main()
