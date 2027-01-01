"""Shared GPU execution, validation and deterministic fixture preparation."""

import platform
from collections import defaultdict
from dataclasses import asdict, replace

import numpy as np

from benchmarks import assets, workloads
from benchmarks.execution import Job, adapter_results, require_cuda_device
from benchmarks.expected_mismatches import EXPECTED_MISMATCHES
from benchmarks.planner import workload_id
from benchmarks.queries import validation
from benchmarks.results import array_digest, digest


def hardware(device):
    import warp as wp

    gpu = wp.get_device(device)
    return {
        "host": platform.node(),
        "gpu": gpu.name,
        "uuid": gpu.uuid,
        "cuda_toolkit": wp.get_cuda_toolkit_version(),
        "driver": wp.get_cuda_driver_version(),
    }


def check_answers(job, geometry, outputs, expected, adapter, peer, *, arithmetic="fp32"):
    try:
        status, detail = validation.validate(
            job.case, geometry, job.inputs, outputs, expected,
            sengi_arithmetic=arithmetic if adapter == "sengi" else None,
        )
        if "id" in detail.get("mismatched_fields", {}):
            return "failed", detail, "invalid GPU primitive witness"
        expectation = (
            EXPECTED_MISMATCHES.get((workload_id(job.case), adapter))
            if peer == "sengi"
            else None
        )
        reason = ""
        if expectation is not None:
            if status == "pass":
                status, reason = "xpass", expectation.reason
            elif status == "mismatch" and validation.matches_expected_mismatch(
                job.case, detail, expectation
            ):
                status, reason = "xfail", expectation.reason
        return status, detail, reason
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        RuntimeError,
    ) as exc:
        return "failed", {"error": f"validation: {type(exc).__name__}: {exc}"}, ""


def load_fixture(key, *, root=None, cache=None):
    name, size, seed, workload = key
    if name in workloads.BUILTINS:
        return workloads.builtin_geometry(name, size, seed=seed, workload=workload)
    return assets.load_geometry(name, size, root=root, cache=cache)


def make_jobs(cases_by_id, geometry, *, draws=None):
    if draws is None:
        draws = workloads.mesh_batches(geometry)
    # Only small point kNN batches share arrays across different k values.
    batches = {}
    for cid, case in cases_by_id.items():
        if (
            case.query == "knn"
            and case.workload in workloads.POINT_WORKLOADS
            and case.batch_size < 1_000_000
        ):
            spec = asdict(case)
            spec["parameters"].pop("k", None)
            input_id = digest(spec)
            if input_id not in batches:
                batches[input_id] = workloads.make_inputs(case, geometry, draws=draws)
            yield Job(case, batches[input_id], cid)
        else:
            yield Job(case, workloads.make_inputs(case, geometry, draws=draws), cid)


def timed_batches(name, geometry, jobs, options, tiers, *, prepared=None):
    state = (
        {"prepared": prepared}
        if prepared is not None and name in ("sengi", "warp")
        else {}
    )
    if name == "sengi" and tiers is not None:
        yield from adapter_results(
            name, geometry, jobs, options, launches=tiers, **state
        )
        return
    grouped = defaultdict(list)
    for job in jobs:
        count = (
            options.launches if tiers is None else tiers.get(job.key, options.launches)
        )
        grouped[count, job.case.order].append(job)
    for (count, _), group in grouped.items():
        yield from adapter_results(
            name, geometry, group, replace(options, launches=count), **state
        )


def reproduce(name, geometry, job, options, record):
    """Regenerate a single GPU answer without timing or retaining the array."""
    ((_, outputs, _, _),) = adapter_results(
        name, geometry, [job], replace(options, launches=1, warmups=1, repeats=0)
    )
    if array_digest(outputs) != record["output_sha256"]:
        raise ValueError(f"{name} did not reproduce its recorded output for {job.key}")
    return outputs


def validate_samples(samples, metadata, repeats):
    require_cuda_device(metadata.get("device"))
    times = np.asarray(samples, dtype=float)
    if times.shape != (repeats,) or not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError(f"invalid timing samples {samples}")
    return times
