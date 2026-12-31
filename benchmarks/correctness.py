"""Replay selected FP32 GPU fixtures in original and Morton order, without timing."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product

import numpy as np
import warp as wp

from benchmarks import runner
from benchmarks.adapters import sengi
from benchmarks.assets import Geometry, discover_assets
from benchmarks.cases import CATALOG, Case
from benchmarks.execution import FIXTURE_KEYS, Job, Timing, require_cuda_device
from benchmarks.ledger import TOOL_ROOT
from benchmarks.morton_order import ordered_launch, row_words
from benchmarks.planner import canonical_plan
from benchmarks.queries.validation import carried_dispute
from benchmarks.results import (
    GOOD,
    VALIDATION_SOURCES,
    file_hash,
    load_arrays,
    load_manifest,
    load_rows,
)
from benchmarks.storage import default_output
from benchmarks.workloads import CORRECTNESS_SWEEPS, TRIANGLE_MODES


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


def compare_launch(case, launch, saved):
    n = case.batch_size
    ordered = ordered_launch(launch, CATALOG[case.query].inputs, "morton")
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
    if manifest.get("suite") != "correctness" or settings["arithmetic"] != "fp32":
        raise ValueError("use a run --suite correctness FP32 snapshot")
    for name in VALIDATION_SOURCES:
        key = "benchmarks/" + name
        if manifest["provenance"]["sources"][key] != file_hash(TOOL_ROOT / key):
            raise ValueError(f"snapshot validation changed in {key}")
    assets = discover_assets()
    for name, fingerprint in manifest["meshes"].items():
        if fingerprint != file_hash(assets[name].path):
            raise ValueError(f"{name} snapshot geometry definition changed")
    canonical = canonical_plan("correctness")
    axes = CORRECTNESS_SWEEPS[sweep]
    expected = set(product(axes["geometry"], axes["size"], queries or TRIANGLE_MODES))
    missing = expected.copy()
    selected = set()
    for item in manifest["plan"]:
        case = item["case"]
        key = case["geometry"], case["size"], case["query"]
        if key in expected:
            cid = item["case_id"]
            if (
                case["geometry"] not in manifest["meshes"]
                or cid not in canonical
                or case != asdict(canonical[cid][0])
            ):
                raise ValueError(
                    f"{cid} does not match the canonical correctness workload"
                )
            selected.add(cid)
            missing.discard(key)
    if missing:
        mesh, size, query = min(missing)
        raise ValueError(
            f"incomplete {sweep} snapshot: missing {len(missing)} cases "
            f"including {mesh}/{size} {query}"
        )
    cases = defaultdict(dict)
    for row in load_rows(root, manifest=manifest, case_ids=selected):
        rows = cases[row["case_id"]]
        if row["adapter"] in rows or (
            row["planned_status"] == "ready"
            and row["adapter"] not in canonical[row["case_id"]][3]
        ):
            raise ValueError("duplicate or unknown snapshot adapter")
        rows[row["adapter"]] = row
    groups = defaultdict(list)
    for cid, rows in cases.items():
        anchor = rows.pop("sengi", None)
        if not anchor or anchor["status"] != "unchecked":
            raise ValueError(f"{cid} needs a completed Sengi snapshot")
        case = Case(**anchor["case"])
        if case.order != "original" or case != canonical[cid][0]:
            raise ValueError(f"{cid} requires the recorded original-order case")
        refs = {}
        for name, row in {"sengi": anchor, **rows}.items():
            if (
                row["status"] != row["planned_status"]
                and row["planned_status"] != "ready"
            ):
                raise ValueError(f"{cid} inconsistent planned adapter status")
            if row["planned_status"] in ("unsupported", "missing"):
                continue
            if row["status"] not in GOOD | {"mismatch", "xfail", "unchecked"} or (
                row["status"] in {"mismatch", "xfail"}
                and (
                    not row["validation"].get("dispute_sha256")
                    or row["validation"].get("contract_failed_rows")
                )
            ):
                raise ValueError(f"{cid} {name} unresolved reference ({row['status']})")
            require_cuda_device(row["metadata"]["device"])
            if row["metadata"]["precision"]["internal"] != "fp32":
                raise ValueError(f"{cid} {name} has no audited FP32 result")
            if name == "sengi":
                continue
            if (
                row["compared_to"] != "sengi"
                or row["case"] != anchor["case"]
                or any(row[key] != anchor[key] for key in FIXTURE_KEYS)
            ):
                raise ValueError(f"{cid} {name} reference fixture differs")
            archive = root / "arrays" / (row["output_sha256"] + ".npz")
            if file_hash(archive) != row["archive_sha256"]:
                raise ValueError(f"{cid} corrupt {name} GPU answers")
            refs[name] = row
        groups[anchor["geometry_sha256"]].append((case, anchor, refs))
    return settings, groups


def check_case(root, geometry, job, launch, anchor, refs):
    saved = load_arrays(root, anchor["output_sha256"])
    order_count, changed, order_example, example = compare_launch(
        job.case, launch, saved
    )
    if order_count:
        return (
            "failed",
            f"Morton restoration differs on {order_count} rows including {order_example}",
        )
    if not changed:
        if any(ref["status"] in {"mismatch", "xfail"} for ref in refs.values()):
            return "carried dispute", "existing reference disagreement"
        verified = any(ref["status"] in GOOD for ref in refs.values())
        return ("identical" if verified else "unchecked"), ""
    # Only a changed case needs host-side contract and cross-library checks.
    actual = sengi.decode_outputs(job.case, [array.numpy() for array in launch.outputs])
    status, detail, _ = runner.check_answers(job, geometry, actual, None, "sengi", None)
    if status != "unchecked":
        return "failed", f"Sengi {status} {detail}"
    verified = False
    carried = []
    for name, ref in refs.items():
        expected = load_arrays(root, ref["output_sha256"])
        status, detail, _ = runner.check_answers(
            job, geometry, expected, actual, name, "sengi"
        )
        if carried_dispute(status, detail, ref["status"], ref["validation"]):
            carried.append(name)
            continue
        if status not in GOOD | {"unchecked"}:
            return "failed", f"{name} {status} {detail}"
        verified |= status in GOOD
    message = f"{changed} changed rows including {example}"
    if carried:
        return (
            "carried dispute",
            f"{message}, unchanged disagreement with {', '.join(carried)}",
        )
    return ("reference validated" if verified else "unverified change"), message


def run(args):
    root = args.snapshot or default_output("correctness")
    sweep = "slow" if args.slow else "fast"
    settings, groups = select(root, sweep, args.query)
    print(f"{sweep} FP32 sweep: {sum(map(len, groups.values()))} cases", flush=True)
    options = Timing(
        device=args.device,
        builder=settings["builder"],
        leaf_size=settings["leaf_size"],
        block_dim=settings["block_dim"],
        arithmetic="fp32",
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
            for case, row, _ in entries
        ]
        for (job, launch, _), (_, anchor, refs) in zip(
            sengi.resident_launches(geometry, jobs, options), entries, strict=True
        ):
            status, detail = check_case(root, geometry, job, launch, anchor, refs)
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
    return int(bool(counts["failed"] or counts["unverified change"]))
