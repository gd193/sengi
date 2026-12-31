"""Measure resident standalone CUDA precision operations."""

import csv
import io
import json
from functools import cache
from pathlib import Path
from statistics import median

import numpy as np
import warp as wp

from benchmarks.codegen import cuobjdump, inspect_cubin, kernel_cubin
from benchmarks.execution import Timing
from benchmarks.ledger import environment, record_path
from benchmarks.ops_kernels import (
    OPERATIONS,
    OPS_FAST_MATH,
    Operation,
    chain_kernel,
    operation_kernel,
)
from benchmarks.results import atomic_file, digest, file_hash, write_json
from benchmarks.timing import Launch, measure

BLOCK_DIM = 128
POLICIES = ("Fp32", "Cfp32")
WORKLOADS = {"latency": (1, 1, 2048), "throughput": (4, 16384, 64)}


def _inputs(operation, rng):
    host = rng.uniform(0.75, 1.25, size=(64, 8, 32)).astype(np.float32)
    if operation.group == "A" and operation.name == "fast_two_sum":
        host[..., 1] *= np.float32(0.5)
    if operation.group == "B":
        host[..., 1] *= np.float32(2**-26)
        host[..., 3] *= np.float32(2**-26)
    if operation.name == "relative_error_enclosure":
        host[..., 2] *= np.float32(2**-12)
    return host


def _resources(kernel, device):
    functions = inspect_cubin(
        kernel_cubin(kernel, device, BLOCK_DIM), include_operations=True
    )
    (caller,) = (
        record
        for record in functions
        if record["name"].endswith("_cuda_kernel_forward")
    )
    return caller


def _measure_row(kernel, host, row, device, timing):
    threads, steps, chains = row["threads"], row["steps"], row["chains"]
    resident = wp.array(host, dtype=wp.float32, device=device)
    launch = Launch(
        kernel,
        [resident, steps, 32],
        [wp.empty((threads, chains), dtype=wp.uint32, device=device)],
        threads,
        device,
        BLOCK_DIM,
    )
    _, samples, metadata = measure(launch, timing, record_clocks=True)
    center = median(samples)
    count = threads * steps * chains
    row.update(
        samples_ms=samples,
        median_ms=center,
        metadata=metadata,
        mad_ms=median(abs(x - center) for x in samples),
    )
    if row["workload"] == "latency":
        row["latency_ns"] = center * 1e6 / count
    else:
        row["throughput_gops"] = count / (center * 1e6)


def _write(output, data):
    write_json(output / "ops.json", data)
    fields = (
        "group",
        "operation",
        "policy",
        "workload",
        "registers",
        "stack_bytes",
        "spill_bytes",
        "timing_status",
        "latency_ns",
        "throughput_gops",
        "median_ms",
        "mad_ms",
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(data["rows"])
    atomic_file(output / "ops.csv", lambda file: file.write(stream.getvalue().encode()))


def run(args, hardware):
    timing = Timing(launches=args.launches, repeats=args.repeats, warmups=args.warmups)
    device = wp.get_device("cuda:0")
    environment_data = environment(hardware)
    environment_data["cuobjdump_sha256"] = file_hash(Path(cuobjdump()))
    config = {
        "select": args.select,
        "launches": args.launches,
        "repeats": args.repeats,
        "warmups": timing.warmups,
        "graph_warmup_ms": timing.graph_warmup_ms,
        "codegen_only": args.codegen_only,
        "block_dim": BLOCK_DIM,
        "fast_math": OPS_FAST_MATH,
    }
    record = record_path(suite_env=environment_data) / "ops" / f"{digest(config)}.json"
    output = Path(args.output)
    cached = json.loads(record.read_text()) if record.is_file() else None
    if cached is not None and not args.codegen_only:
        _write(output, cached)
        print(f"Reused {record}")
        return 0
    candidates = (Operation("control", "empty", "v[0]", "v[0]"), *OPERATIONS)
    operations = [op for op in candidates if not args.select or op.name in args.select]
    if args.select and {op.name for op in operations} != set(args.select):
        raise ValueError("ops selection contains an unknown operation")

    @cache
    def prepare(kernel):
        wp.load_module(kernel.module, device=device, block_dim=BLOCK_DIM)

    @cache
    def resources(kernel):
        return _resources(kernel, device)

    rows = []
    for op in operations:
        for policy in POLICIES:
            expression = op.expression(policy)
            operation = operation_kernel(expression, fast_math=OPS_FAST_MATH)
            prepare(operation)
            for workload, (chains, threads, steps) in WORKLOADS.items():
                kernel = chain_kernel(expression, chains)
                prepare(kernel)
                if cached is not None:
                    continue
                caller, loop = resources(operation), resources(kernel)
                row = {
                    "group": op.group,
                    "operation": op.name,
                    "policy": policy,
                    "workload": workload,
                    "registers": caller["registers"],
                    "stack_bytes": caller["stack_bytes"],
                    "spill_bytes": caller["spill_bytes"],
                    "callees": caller["callees"],
                    "loop": loop,
                    "threads": threads,
                    "steps": steps,
                    "chains": chains,
                }
                if op.name == "sum_0":
                    row["timing_status"] = "not_applicable"
                elif not args.codegen_only:
                    host = _inputs(op, np.random.default_rng(42))
                    _measure_row(kernel, host, row, device, timing)
                rows.append(row)
    if cached is not None:
        _write(output, cached)
        print(f"Reused {record}")
        return 0
    data = {
        "config": config,
        "hardware": hardware,
        "rows": rows,
        "summary": {
            "operation_count": len(operations),
            "row_count": len(rows),
            "timed": any("samples_ms" in row for row in rows),
        },
    }
    write_json(record, data)
    _write(output, data)
    print(f"{len(rows)} rows written to {output} and recorded at {record}")
    return 0
