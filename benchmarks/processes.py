"""Launch isolated benchmark processes and enforce independent timing passes."""

import json
import os
import subprocess
import sys
from time import monotonic

from benchmarks.gpu import reserve_gpu
from benchmarks.ledger import TOOL_ROOT
from benchmarks.results import (
    write_json,
)


def codegen(config, source, staging, gpu, prepare_gpu):
    if prepare_gpu is None or prepare_gpu in (gpu.uuid, gpu.index):
        return worker("codegen", config, source, staging, gpu=gpu)

    def compatible(info):
        return all(
            info[key] == gpu.hardware[key]
            for key in ("compute_cap", "driver_version", "cuda_toolkit")
        )

    with reserve_gpu(prepare_gpu, eligible=compatible) as compiler:
        return worker("codegen", config, source, staging, gpu=compiler)


def worker(mode, config, source, staging, *, gpu):
    request = staging / "request.json"
    output = staging / "response.json"
    write_json(request, config | {"gpu_uuid": gpu.uuid})
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": gpu.uuid,
        "PYTHONPATH": os.pathsep.join((str(source / "src"), str(TOOL_ROOT))),
        "PYTHONSAFEPATH": "1",
        "PYTHONUNBUFFERED": "1",
    }
    start = monotonic()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.changed_worker",
            mode,
            str(request),
            str(output),
        ],
        cwd=source,
        env=env,
        check=True,
        pass_fds=(gpu.fd,),
    )
    result = json.loads(output.read_text())
    result["wall_seconds"] = monotonic() - start
    return result


def timings(
    source,
    staging,
    cases,
    binaries,
    runs,
    *,
    gpu,
    anchor,
    baseline_cases=None,
    references=None,
    refresh=None,
    checkpoints,
    budget_root,
    recording=False,
    builds=None,
    launches=None,
    expected_inputs=None,
    warm_retry=False,
    arithmetic="fp32",
):
    if not cases and not builds:
        return [], []
    config = {
        "binaries": str(binaries),
        "cases": cases,
        "launches": {
            cid: count for cid, count in (launches or {}).items() if cid in cases
        },
        "baseline_cases": {
            cid: row for cid, row in (baseline_cases or {}).items() if cid in cases
        },
        "expected_inputs": expected_inputs or {},
        "recording": recording,
        "builds": builds or {},
        "budget_root": str(budget_root),
        "control_anchor": anchor,
        "arithmetic": arithmetic,
    }
    refs = {cid: row for cid, row in (references or {}).items() if cid in cases}
    results = []
    for index in range(runs):
        request = config | {
            "references": refs,
            "refresh_references": refresh if index == 0 and refresh else {},
            "checkpoint": str(checkpoints / str(index)),
            "warm_retry": warm_retry and index == 0,
        }
        print(f"Timing run {index + 1}/{runs}", flush=True)
        measured = worker("timing", request, source, staging, gpu=gpu)
        results.append(measured)
        if measured["drift"]:
            return results, [dict(issue, run=index + 1) for issue in measured["drift"]]
        if measured.get("builds", {}).keys() != set(builds or {}):
            raise ValueError("timing worker returned an incomplete build matrix")
        if measured["cases"].keys() != cases.keys():
            raise ValueError("timing worker returned an incomplete case matrix")
        if not index:
            for cid, row in measured["cases"].items():
                config["launches"].setdefault(cid, row["metadata"]["launches"])
                measured_refs = row.get("references", {})
                if measured_refs.keys() != set((refresh or {}).get(cid, ())):
                    raise ValueError(
                        f"incomplete reference measurements for case {cid}"
                    )
                refs[cid] = refs.get(cid, {}) | measured_refs
                if recording:
                    # Later processes still time Sengi independently. They can reuse
                    # the first pass's validation only for an exact digest match.
                    config["baseline_cases"][cid] = {
                        "geometry_sha256": row["geometry_sha256"],
                        "input_sha256": row["input_sha256"],
                        "checks_by_digest": {row["output_sha256"]: row["checks"]},
                    }
        for cid, row in measured["cases"].items():
            if row["metadata"]["launches"] != config["launches"][cid]:
                raise ValueError(f"launch tier changed while timing case {cid}")
    return results, []
