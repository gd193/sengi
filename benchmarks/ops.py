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
from benchmarks.gpu import gpu_environment, timing_queue
from benchmarks.ledger import environment, record_path
from benchmarks.ops_kernels import OPERATIONS, Operation, chain_kernel, operation_kernel
from benchmarks.results import atomic_file, digest, file_hash, write_json
from benchmarks.timing import Launch, measure

BLOCK_DIM = 128
POLICIES = ("Fp32", "Cfp32")
WORKLOADS = {"latency": (1, 1, 2048), "throughput": (4, 16384, 64)}


def _predicate_cases(name):
    tiny = 2.0**-27
    if name.startswith("orient2d"):
        return ([0, 0, 1, 1, 2, 2], [tiny, 2*tiny, 1, 1, 2, 2],
                [tiny, tiny, 1, 1, 2, 2])
    if name.startswith("orient3d"):
        plane = [256, 0, 256, 0, 256, 256, 256, 256, 512]
        shifted = 2.0**-19
        return ([0, 0, 0, *plane], [0, 0, shifted, *plane],
                [shifted, shifted, 2*shifted, *plane])
    return ([1, 0, 1, 0, 1, 1, 1, 1, 2],)


def _inputs(operation, rng, hard_lanes):
    host = rng.uniform(0.75, 1.25, size=(64, 8, 32)).astype(np.float32)
    if operation.group == "A" and operation.name == "fast_two_sum":
        host[..., 1] *= np.float32(0.5)
    if operation.group == "B":
        host[..., 1] *= np.float32(2**-26)
        host[..., 3] *= np.float32(2**-26)
    if operation.name == "relative_error_enclosure":
        host[..., 2] *= np.float32(2**-12)
    if hard_lanes:
        hard = _predicate_cases(operation.name)
        for warp in range(2):
            for lane in range(hard_lanes):
                case = hard[(lane + warp) % len(hard)]
                host[32*warp + lane, :, :len(case)] = case
    return host


def _resources(kernel, device):
    functions = inspect_cubin(kernel_cubin(kernel, device, BLOCK_DIM), include_operations=True)
    caller, = (record for record in functions if record["name"].endswith("_cuda_kernel_forward"))
    return caller


def _stage_rates(kernel, host, device):
    fixture = host.reshape(-1, host.shape[-1])
    sample = wp.array(fixture, dtype=wp.float32, device=device)
    output_words = wp.empty((len(fixture), 6), dtype=wp.float32, device=device)
    wp.launch(kernel, len(fixture), inputs=[sample, 32], outputs=[output_words],
              device=device, block_dim=BLOCK_DIM)
    counts = np.bincount(output_words.numpy()[:, 0].astype(int) // 3, minlength=6)
    stages = ("A", "B", "C", "full", "scaled", "cutoff")
    return dict(zip(stages, (count.item() / len(fixture) for count in counts), strict=True))


def _measure_row(kernel, host, row, device, args):
    threads, steps, chains = row["threads"], row["steps"], row["chains"]
    resident = wp.array(host, dtype=wp.float32, device=device)
    launch = Launch(kernel, [resident, steps, 32],
                    [wp.empty((threads, chains), dtype=wp.uint32, device=device)],
                    threads, device, BLOCK_DIM)
    _, samples, metadata = measure(launch, args, record_clocks=True)
    center = median(samples)
    count = threads * steps * chains
    row.update(samples_ms=samples, median_ms=center, metadata=metadata,
               mad_ms=median(abs(x - center) for x in samples))
    if row["workload"] == "latency":
        row["latency_ns"] = center * 1e6 / count
    else:
        row["throughput_gops"] = count / (center * 1e6)


def _write(output, data):
    write_json(output / "ops.json", data)
    fields = ("group", "operation", "policy", "workload", "input_case", "registers",
              "stack_bytes", "spill_bytes", "hard_lanes", "timing_status",
              "latency_ns", "throughput_gops", "median_ms", "mad_ms")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(data["rows"])
    atomic_file(output / "ops.csv", lambda file: file.write(stream.getvalue().encode()))


def run(args):
    if args.codegen_only:
        return _run(args)
    with timing_queue():
        return _run(args)


def _run(args):
    index = 1 if args.codegen_only else 0
    device = wp.get_device("cuda:0")
    hardware = gpu_environment(index)
    if str(device.uuid).removeprefix("GPU-").lower() != hardware["uuid"].removeprefix("GPU-").lower():
        raise ValueError(f"expose only physical GPU {index} for this ops command")
    environment_data = environment()
    environment_data["cuda_toolkit"] = list(wp.get_cuda_toolkit_version())
    environment_data["cuobjdump_sha256"] = file_hash(Path(cuobjdump()))
    config = dict(select=args.select, launches=args.launches, repeats=args.repeats,
                  warmups=args.warmups, codegen_only=args.codegen_only, block_dim=BLOCK_DIM)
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
        if not args.codegen_only:
            # Only GPU 1 may compile a module. GPU 0 requires a prepared cubin.
            kernel_cubin(kernel, device, BLOCK_DIM)
        wp.load_module(kernel.module, device=device, block_dim=BLOCK_DIM)

    @cache
    def resources(kernel):
        return _resources(kernel, device)

    rows = []
    for op in operations:
        predicate = op.group == "D"
        policies = ("both",) if predicate else POLICIES
        for policy in policies:
            expression = op.expression("Fp32" if policy == "both" else policy)
            operation = operation_kernel(expression)
            prepare(operation)
            record_kernel = None
            if predicate:
                record_expression = op.twin.replace("RECORD", "true")
                record_kernel = operation_kernel(record_expression)
                prepare(record_kernel)
            for workload, (chains, threads, steps) in WORKLOADS.items():
                kernel = chain_kernel(expression, chains)
                prepare(kernel)
                if cached is not None:
                    continue
                caller, loop = resources(operation), resources(kernel)
                mixes = (0, 1, 4, 16) if predicate and workload == "throughput" else (None,)
                for hard_lanes in mixes:
                    row = dict(group=op.group, operation=op.name, policy=policy, workload=workload,
                               registers=caller["registers"], stack_bytes=caller["stack_bytes"],
                               spill_bytes=caller["spill_bytes"], callees=caller["callees"], loop=loop,
                               threads=threads, steps=steps, chains=chains)
                    if predicate and workload == "latency":
                        row["input_case"] = "easy_fixture_row_0"
                    if hard_lanes is not None:
                        row["hard_lanes"] = hard_lanes
                    if op.name == "sum_0":
                        row["timing_status"] = "not_applicable"
                    elif not args.codegen_only:
                        host = _inputs(op, np.random.default_rng(42), hard_lanes)
                        if hard_lanes is not None:
                            row["stage_rates"] = _stage_rates(record_kernel, host, device)
                        _measure_row(kernel, host, row, device, args)
                    rows.append(row)
    if cached is not None:
        _write(output, cached)
        print(f"Reused {record}")
        return 0
    data = {"config": config, "hardware": hardware, "rows": rows,
            "summary": {"operation_count": len(operations), "row_count": len(rows),
                        "timed": any("samples_ms" in row for row in rows)}}
    write_json(record, data)
    _write(output, data)
    print(f"{len(rows)} rows written to {output} and recorded at {record}")
    return 0
