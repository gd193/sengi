"""Replay selected Sengi GPU fixtures in original and Morton order, without timing."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product

import numpy as np
import warp as wp

from benchmarks.adapters import sengi
from benchmarks.assets import Geometry, discover_assets
from benchmarks.cases import CATALOG
from benchmarks.execution import Job, Timing, require_cuda_device
from benchmarks.ledger import TOOL_ROOT
from benchmarks.morton_order import ordered_launch, row_words
from benchmarks.planner import canonical_plan
from benchmarks.results import (
    file_hash,
    load_arrays,
    load_manifest,
    load_rows,
)
from benchmarks.storage import default_output
from benchmarks.workloads import REPLAY_SWEEPS, TRIANGLE_MODES


@wp.kernel
def _compare(
    original: wp.array[wp.uint32],
    restored: wp.array[wp.uint32],
    saved: wp.array[wp.uint32],
    width: int,
    flags: wp.array[int],
):
    i = wp.tid()
    differences = flags[i]
    for k in range(width):
        j = i * width + k
        if original[j] != restored[j]:
            differences = differences | 1
        if original[j] != saved[j]:
            differences = differences | 2
    flags[i] = differences


@wp.kernel
def _summarize(flags: wp.array[int], summary: wp.array[int]):
    i = wp.tid()
    for k in range(2):
        if (flags[i] & (1 << k)) != 0:
            wp.atomic_add(summary, k, 1)
            wp.atomic_max(summary, k + 2, i)


def packed_outputs(case, saved):
    if case.query != "nearest_selected":
        return tuple(saved[key] for key in CATALOG[case.query].outputs)
    # The device policy returns a zero-initialized struct on misses. The
    # adapter decodes its distance and ID to the public miss sentinels.
    status = saved["status"]
    selected = np.zeros(len(status), dtype=sengi.Selected.numpy_dtype())
    selected["point"] = saved["point"]
    for key in ("distance", "id"):
        selected[key][status == 1] = saved[key][status == 1]
    return selected, status


def compare_launch(job, launch, saved):
    case = job.case
    n = case.batch_size
    rows = {name: job.inputs[name] for name in CATALOG[case.query].inputs}
    ordered = ordered_launch(launch, rows, "morton")
    # Restoration writes separate buffers. Run original last because the
    # sorted query uses the original output buffers as scratch.
    ordered()
    launch()
    flags = wp.zeros(n, dtype=wp.int32, device=launch.device)
    summary = wp.zeros(4, dtype=wp.int32, device=launch.device)
    for original, restored, expected in zip(
        launch.outputs, ordered.outputs, packed_outputs(case, saved), strict=True
    ):
        words = row_words(original)
        host = np.ascontiguousarray(expected).view(np.uint32).reshape(-1)
        if len(expected) != n or host.size != words.size:
            raise ValueError(f"{case.query} snapshot output layout changed")
        reference = wp.array(host, dtype=wp.uint32, device=launch.device)
        wp.launch(
            _compare,
            n,
            [words, row_words(restored), reference, words.size // n, flags],
            device=launch.device,
        )
    wp.launch(_summarize, n, [flags, summary], device=launch.device)
    return summary.numpy().tolist()


def select(root, sweep, queries):
    manifest = load_manifest(root)
    settings = manifest["settings"]
    if manifest.get("suite") != "replay" or settings["arithmetic"] not in (
        "fp32",
        "cfp32",
    ):
        raise ValueError("use a run --suite replay Sengi snapshot")
    for name in ("cases.py", "workloads.py", "assets.py", "planner.py"):
        key = "benchmarks/" + name
        if manifest["provenance"]["sources"][key] != file_hash(TOOL_ROOT / key):
            raise ValueError(f"snapshot fixture changed in {key}")
    assets = discover_assets()
    for name, fingerprint in manifest["meshes"].items():
        if fingerprint != file_hash(assets[name].path):
            raise ValueError(f"{name} snapshot geometry definition changed")
    canonical = canonical_plan("replay")
    axes = REPLAY_SWEEPS[sweep]
    expected = set(product(axes["geometry"], axes["size"], queries or TRIANGLE_MODES))
    missing = expected.copy()
    selected = set()
    for item in manifest["plan"]:
        case = item["case"]
        key = case["geometry"], case["size"], case["query"]
        if key in expected:
            cid = item["case_id"]
            if (
                item["adapter"] != "sengi"
                or item["planned_status"] != "ready"
                or cid in selected
                or case["geometry"] not in manifest["meshes"]
                or cid not in canonical
                or case != asdict(canonical[cid][0])
            ):
                raise ValueError(f"{cid} does not match the canonical replay workload")
            selected.add(cid)
            missing.discard(key)
    if missing:
        mesh, size, query = min(missing)
        raise ValueError(
            f"incomplete {sweep} snapshot: missing {len(missing)} cases "
            f"including {mesh}/{size} {query}"
        )
    groups = defaultdict(list)
    for row in load_rows(root, manifest=manifest, case_ids=selected):
        cid = row["case_id"]
        if row["adapter"] != "sengi" or row["status"] != "unchecked":
            raise ValueError(f"{cid} needs a completed Sengi snapshot")
        require_cuda_device(row["metadata"]["device"])
        if row["metadata"]["precision"]["internal"] != settings["arithmetic"]:
            raise ValueError(f"{cid} arithmetic differs from snapshot")
        archive = root / "arrays" / (row["output_sha256"] + ".npz")
        if file_hash(archive) != row["archive_sha256"]:
            raise ValueError(f"{cid} corrupt Sengi snapshot")
        groups[row["geometry_sha256"]].append((canonical[cid][0], row))
    return settings, groups


def check_case(root, job, launch, anchor):
    saved = load_arrays(root, anchor["output_sha256"])
    order_count, changed, order_example, example = compare_launch(job, launch, saved)
    if order_count:
        return (
            "failed",
            f"Morton restoration differs on {order_count} rows including {order_example}",
        )
    if changed:
        return "changed", f"{changed} rows including {example}"
    return "identical", ""


def run(args):
    root = args.snapshot or default_output("replay")
    sweep = "slow" if args.slow else "fast"
    settings, groups = select(root, sweep, args.query)
    print(
        f"{sweep} {settings['arithmetic']} replay: {sum(map(len, groups.values()))} cases",
        flush=True,
    )
    options = Timing(
        builder=settings["builder"],
        leaf_size=settings["leaf_size"],
        block_dim=settings["block_dim"],
        arithmetic=settings["arithmetic"],
    )
    counts = Counter()
    for geometry_key, entries in groups.items():
        case = entries[0][0]
        geometry = Geometry(
            case.geometry,
            case.size,
            "triangles",
            load_arrays(root, geometry_key),
            closed=True,
        )
        jobs = [
            Job(case, load_arrays(root, row["input_sha256"]), row["case_id"])
            for case, row in entries
        ]
        for (job, launch, _), (_, anchor) in zip(
            sengi.resident_launches(geometry, jobs, options), entries, strict=True
        ):
            status, detail = check_case(root, job, launch, anchor)
            counts[status] += 1
            if status != "identical":
                print(
                    job.case.geometry,
                    job.case.size,
                    job.case.query,
                    job.key,
                    status,
                    detail,
                )
    print(dict(counts))
    return int(bool(counts["failed"] or counts["changed"]))
