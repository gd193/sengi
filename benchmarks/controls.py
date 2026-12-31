"""Fixed benchmark-owned kernels for detecting GPU timing drift."""

from dataclasses import replace

import warp as wp

from benchmarks.timing import Launch, measure

CONTROL_LAUNCHES = 256
CONTROL_WARMUP_MS = 300
MIN_CONTROL_SAMPLE_MS = 1.0


@wp.kernel
def memory_copy(source: wp.array(dtype=float), output: wp.array(dtype=float)):
    i = wp.tid()
    output[i] = source[i]


@wp.kernel
def arithmetic(source: wp.array(dtype=float), output: wp.array(dtype=float)):
    i = wp.tid()
    x = source[i]
    for _ in range(64):
        x = wp.sqrt(x + 1.0)
    output[i] = x


def preload(device):
    wp.load_module(memory_copy.module, device=device, block_dim=256)


def control_record(samples, metadata):
    launches = metadata["launches"]
    if not samples or not all(sample * launches >= MIN_CONTROL_SAMPLE_MS for sample in samples):
        raise ValueError(f"each GPU control graph sample must be at least {MIN_CONTROL_SAMPLE_MS:g} ms")
    return {"samples_ms": samples, "launches": launches, "sm_clock_mhz": metadata["sm_clock_mhz"]}


def measure_controls(options):
    # Batch launches so the CUDA-event timer can resolve a 1% change.
    options = replace(options, launches=CONTROL_LAUNCHES, graph_warmup_ms=CONTROL_WARMUP_MS)
    device = wp.get_device(options.device)
    source = wp.full(1 << 20, 2.0, dtype=wp.float32, device=device)
    output = wp.empty_like(source)
    controls = {}
    for name, kernel in (("memory_copy", memory_copy), ("arithmetic", arithmetic)):
        launch = Launch(kernel, [source], [output], len(source), device, 256)
        _, samples, metadata = measure(launch, options, record_clocks=True)
        controls[name] = control_record(samples, metadata)
    return controls
