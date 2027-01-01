"""Publish resumable performance runs and original-order correctness snapshots."""

from __future__ import annotations

import fcntl
import importlib.metadata
import importlib.util
import platform
import subprocess
import tomllib
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks import discovery, runner, workloads
from benchmarks.adapters import native
from benchmarks.execution import (
    Timing,
    selected_suite,
)
from benchmarks.planner import execution_groups, fixture_key
from benchmarks.results import (
    RUN_SCHEMA,
    array_digest,
    digest,
    file_hash,
    load_arrays,
    store_arrays,
    write_report,
)
from benchmarks.storage import (
    BASELINE_LIMIT,
    SNAPSHOT_LIMIT,
    budget,
    preflight,
    read_record,
    save_record,
)

ROOT = Path(__file__).resolve().parents[1]


def provenance(options, selected):
    package = Path(importlib.util.find_spec("sengi").origin).parent
    sources = {}
    for prefix, base in (("benchmarks", ROOT / "benchmarks"), ("sengi", package)):
        for path in sorted(base.rglob("*")):
            if path.suffix in {".py", ".h", ".cpp", ".cu", ".slang"}:
                sources[prefix + "/" + str(path.relative_to(base))] = file_hash(path)
    return {
        "commit": subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
        ).strip(),
        "dirty": bool(
            subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain"])
        ),
        "sources": sources,
        "binaries": native.fingerprints(options.binaries, selected),
        "versions": {
            "python": platform.python_version(),
            **{
                p: importlib.metadata.version(p)
                for p in ("numpy", "jax", "jaxlib", "warp-lang", "trimesh")
            },
            "sengi": tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
                "version"
            ],
        },
    }


def publish(root, item, **data):
    save_record(root / "results" / (item["id"] + ".json"), data)


def observations(detail, times):
    observation = {
        key: detail[key] for key in ("hit_rate", "cap_frequency") if key in detail
    }
    if "sampling" in detail:
        sampling = detail["sampling"]
        observation.update(
            accepted_samples_per_s=float(
                sampling["accepted"] * 1000 / np.median(times)
            ),
            null_fraction=sampling["null_fraction"],
        )
    return observation


def comparison_peer(anchor, cid, name):
    peer, outputs = anchor.get(cid, (None, None))
    if name in native.KD_VARIANTS and peer in native.KD_VARIANTS:
        return None, None
    return peer, outputs


def save_measurement(
    root,
    item,
    job,
    geometry,
    geo_hash,
    input_hash,
    outputs,
    samples,
    metadata,
    options,
    anchor,
    snapshot,
):
    name = item["adapter"]
    times = runner.validate_samples(samples, metadata, options.repeats)
    output_key = store_arrays(root, outputs) if snapshot else array_digest(outputs)
    peer, expected = comparison_peer(anchor, job.key, name)
    status, detail, reason = runner.check_answers(
        job, geometry, outputs, expected, name, peer, arithmetic=options.arithmetic
    )
    publish(
        root,
        item,
        status=status,
        validation=detail,
        reason=reason,
        compared_to=peer,
        observation=observations(detail, times),
        samples_ms=times.tolist(),
        metadata=metadata,
        output_sha256=output_key,
        **(
            {"archive_sha256": file_hash(root / "arrays" / (output_key + ".npz"))}
            if snapshot
            else {}
        ),
        geometry_sha256=geo_hash,
        input_sha256=input_hash,
    )
    return status


def execute_group(
    root,
    group,
    geometry,
    options,
    resume,
    *,
    snapshot=False,
    calibrate=False,
    draws=None,
    geo_hash=None,
    prepared=None,
):
    def identify(arrays):
        return store_arrays(root, arrays) if snapshot else array_digest(arrays)

    if geo_hash is None:
        geo_hash = identify(geometry.arrays)
    batches = {
        job.key: (job, identify(job.inputs))
        for job in runner.make_jobs(
            {item["case_id"]: case for item, case in group}, geometry, draws=draws
        )
    }

    by_adapter = defaultdict(list)
    anchor = {}
    for item, case in group:
        by_adapter[item["adapter"]].append(item)
    order = sorted(by_adapter, key=lambda x: (x != "sengi", x))
    tiers = {} if calibrate else None
    completed = {}
    if resume:
        for item, _ in group:
            path = root / "results" / (item["id"] + ".json")
            if not path.is_file():
                continue
            old = read_record(path)
            cid = item["case_id"]
            if old["status"] in {"failed", "pending"}:
                continue
            if (
                old["geometry_sha256"] != geo_hash
                or old["input_sha256"] != batches[cid][1]
            ):
                raise ValueError(f"fixture changed while resuming {cid}")
            if snapshot:
                load_arrays(root, old["output_sha256"])
            if calibrate and item["adapter"] == "sengi":
                tiers[cid] = old["metadata"]["launches"]
            completed[item["id"]] = old
        # A missing adapter before the first valid answer can become the
        # comparison anchor and, for Sengi, set a new launch tier. Invalidate
        # dependent records on disk before publishing any recovered answer,
        # so a second interruption cannot leave the old comparisons in use.
        anchored = set()
        recovering = set()
        for name in order:
            for item in by_adapter[name]:
                cid = item["case_id"]
                if cid in anchored:
                    continue
                old = completed.get(item["id"])
                if old is None:
                    recovering.add(cid)
                elif cid in recovering:
                    publish(
                        root, item, status="pending", reason="comparison anchor changed"
                    )
                    del completed[item["id"]]
                elif old["status"] == "unchecked":
                    anchored.add(cid)
    unfinished = {item["case_id"] for item, _ in group if item["id"] not in completed}
    for name in order:
        pending = {}
        for item in by_adapter[name]:
            cid = item["case_id"]
            if cid not in unfinished:
                continue
            old = completed.get(item["id"])
            if old is None:
                pending[cid] = item
            elif cid not in anchor and old["status"] == "unchecked":
                if snapshot:
                    answers = load_arrays(root, old["output_sha256"])
                else:
                    answers = runner.reproduce(
                        name, geometry, batches[cid][0], options, old
                    )
                anchor[cid] = (name, answers)
        if not pending:
            continue
        jobs = [batches[k][0] for k in pending]
        try:
            stream = runner.timed_batches(
                name, geometry, jobs, options, tiers, prepared=prepared
            )
            for job, outputs, samples, metadata in stream:
                item = pending[job.key]
                if calibrate and name == "sengi":
                    tiers[job.key] = metadata["launches"]
                status = save_measurement(
                    root,
                    item,
                    job,
                    geometry,
                    geo_hash,
                    batches[job.key][1],
                    outputs,
                    samples,
                    metadata,
                    options,
                    anchor,
                    snapshot,
                )
                if job.key not in anchor and status == "unchecked":
                    anchor[job.key] = (name, outputs)
                del pending[job.key]
            if pending:
                raise RuntimeError(
                    f"adapter returned no answer for {len(pending)} selected cases"
                )
        except Exception as exc:  # noqa: BLE001 -- record adapter failures and continue the matrix
            for item in pending.values():
                publish(
                    root, item, status="failed", reason=f"{type(exc).__name__}: {exc}"
                )
            print(f"{name}: {type(exc).__name__}: {exc}", flush=True)


def run(args, jobs, hardware):
    if selected_suite(args) == "correctness" and args.arithmetic != "fp32":
        raise ValueError("correctness snapshots require fp32")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    options = Timing(
        args.builder,
        args.leaf_size,
        Timing.device,
        args.launches,
        args.repeats,
        args.warmups,
        args.block_dim,
        args.binaries.resolve(),
        args.reference_leaf_size,
        args.arithmetic,
    )
    options.report(row[0] for row in jobs.values())
    snapshot = selected_suite(args) == "correctness"
    limit = SNAPSHOT_LIMIT if snapshot else BASELINE_LIMIT
    if snapshot and (
        args.count and args.count != [8192] or args.seed or args.params or args.workload
    ):
        raise ValueError(
            "correctness snapshots require the canonical 8192-query workload"
        )
    if snapshot:
        from benchmarks.planner import canonical_plan

        canonical = canonical_plan("correctness")
        if any(
            cid not in canonical or row[:3] != canonical[cid][:3]
            for cid, row in jobs.items()
        ):
            raise ValueError("the selection is outside the canonical FP32 snapshot")
    hw = hardware | {"host": platform.node(), "protocol": discovery.protocol_identity()}
    preflight(
        root,
        (row[0] for row in jobs.values()),
        limit,
        device=options.device if hw.get("uuid") else None,
    )
    settings = {**asdict(options), "binaries": str(options.binaries)}
    native_pairs = set()
    groups = defaultdict(dict)
    rows = []
    for cid, (case, primitive, closed, adapters) in jobs.items():
        for name, reason in adapters.items():
            item = {
                "case": asdict(case),
                "case_id": cid,
                "adapter": name,
                "builder": options.builder if name == "sengi" else None,
            }
            if not reason and name in native.NAMES:
                native_pairs.add((name, primitive))
                missing = native.available(name, case, primitive, options)
            else:
                missing = None
            item.update(
                planned_status="unsupported"
                if reason
                else "missing"
                if missing
                else "ready",
                planned_reason=reason or missing or "",
            )
            rows.append(item)
            groups[fixture_key(case)].setdefault(cid, []).append(item)
    manifest = {
        "schema": RUN_SCHEMA,
        "suite": selected_suite(args),
        "settings": settings | {"calibrate": args.calibrate},
        "hardware": hw,
        "provenance": provenance(options, native_pairs),
        "plan": rows,
    }
    if snapshot:
        from benchmarks.assets import discover_assets

        catalog = discover_assets(args.assets)
        manifest["meshes"] = {
            name: file_hash(catalog[name].path)
            for name in {case.geometry for case, *_ in jobs.values()}
        }
    # Include the complete plan, provenance, hardware and timing protocol in
    # every result filename. The record checksum binds its contents to that ID.
    run_key = digest(manifest)
    for item in rows:
        item["id"] = digest([run_key, item["case_id"], item["adapter"]])
    device = nullcontext()
    if hw.get("uuid"):
        import warp as wp

        device = wp.ScopedDevice(options.device)
    with device, budget(root, limit), (root / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = root / "run.json"
        if saved.exists():
            if not args.resume or digest(read_record(saved)) != digest(manifest):
                raise ValueError(
                    "output already contains a run; resume requires identical settings, plan, environment and sources"
                )
        else:
            save_record(saved, manifest)
        try:
            if hw.get("uuid") and selected_suite(args) in (
                "mesh",
                "baseline",
                "boundary",
            ):
                from benchmarks.controls import measure_controls

                measure_controls(options)
            for key, items in groups.items():
                active = {}
                for cid, entries in items.items():
                    for item in entries:
                        if item["planned_status"] == "ready":
                            active.setdefault(cid, []).append(item)
                        else:
                            publish(
                                root,
                                item,
                                status=item["planned_status"],
                                reason=item["planned_reason"],
                            )
                if not active:
                    continue
                print(
                    f"{key[0]}/{key[1]}: {sum(map(len, active.values()))} executions",
                    flush=True,
                )
                try:
                    geom = runner.load_fixture(key, root=args.assets, cache=args.cache)
                except (OSError, RuntimeError, ValueError) as exc:
                    for entries in active.values():
                        for item in entries:
                            publish(root, item, status="failed", reason=str(exc))
                    continue
                geo_hash = (
                    store_arrays(root, geom.arrays)
                    if snapshot
                    else array_digest(geom.arrays)
                )
                draws = workloads.mesh_batches(geom)
                fixture_cases = {cid: jobs[cid][0] for cid in active}
                prepared = {
                    "sengi_cases": tuple(
                        fixture_cases[cid]
                        for cid, entries in active.items()
                        if any(item["adapter"] == "sengi" for item in entries)
                    )
                }
                for cases in execution_groups(fixture_cases):
                    execute_group(
                        root,
                        [
                            (item, case)
                            for cid, case in cases.items()
                            for item in active[cid]
                        ],
                        geom,
                        options,
                        args.resume,
                        snapshot=snapshot,
                        calibrate=args.calibrate,
                        geo_hash=geo_hash,
                        draws=draws,
                        prepared=prepared,
                    )
                del geom, draws, prepared
        except (KeyboardInterrupt, SystemExit):
            write_report([root], root / "summary.csv")
            raise
        rows = write_report([root], root / "summary.csv")
        counts = Counter(r["status"] for r in rows)
        print(dict(counts), root / "summary.csv", flush=True)
        for row in rows:
            if row["status"] == "xpass":
                print(
                    f"XPASS {row['geometry']}/{row['size']} {row['query']} "
                    f"({row['adapter']}, {row['case_id']}) {row['reason']}",
                    flush=True,
                )
        explicit_unsupported = (
            all(
                len(values or ()) == 1
                for values in (args.mesh, args.query, args.adapter)
            )
            and counts["unsupported"]
        )
        return int(
            bool(explicit_unsupported)
            or any(counts[x] for x in ("failed", "mismatch", "pending", "xpass"))
            or (bool(args.adapter) and bool(counts["missing"]))
            or not any("median_ms" in r for r in rows)
        )
