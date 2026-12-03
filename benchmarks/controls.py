"""Fixed benchmark-owned kernels for detecting GPU timing drift."""

import warp as wp

from benchmarks.adapters._timing import Launch, measure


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


def measure_controls(options):
    device = wp.get_device(options.device)
    source = wp.full(1 << 20, 2.0, dtype=wp.float32, device=device)
    output = wp.empty_like(source)
    controls = {}
    for name, kernel in (("memory_copy", memory_copy), ("arithmetic", arithmetic)):
        launch = Launch(kernel, [source], [output], len(source), device, 256)
        _, samples, metadata = measure(launch, options, record_clocks=True)
        controls[name] = {"samples_ms": samples, "sm_clock_mhz": metadata["sm_clock_mhz"]}
    return controls
