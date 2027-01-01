"""Data shared by the benchmark runner and implementation adapters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from benchmarks.cases import Case


@dataclass(frozen=True)
class Job:
    case: Case
    inputs: dict[str, np.ndarray]
    key: str


TIMING_SCOPES = {
    "original": "resident kernel",
    "morton": "resident Morton sort, varying input gather, query and output restoration",
    "presorted": "resident kernel on Morton-ordered inputs",
}


def selected_suite(args):
    return args.suite or "mesh"


def require_cuda_device(device):
    if not isinstance(device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", device):
        raise ValueError("benchmarks require a CUDA GPU")


@dataclass(frozen=True)
class Timing:
    builder: str = "sah"
    leaf_size: int = 4
    device: str = "cuda:0"
    launches: int = 1
    repeats: int = 3
    warmups: int = 1
    block_dim: int | None = None
    binaries: Path = Path("output/benchmarks/bin")
    reference_leaf_size: int = 4
    arithmetic: str = "fp32"
    graph_warmup_ms: int = 0

    def __post_init__(self):
        require_cuda_device(self.device)
        if self.device == "cuda":
            import warp as wp

            object.__setattr__(self, "device", str(wp.get_device(self.device)))

    def report(self, cases):
        sizes = sorted({case.batch_size for case in cases})
        print(
            f"Timing arithmetic={self.arithmetic} builder={self.builder} "
            f"leaf_size={self.leaf_size} reference_leaf_size={self.reference_leaf_size} "
            f"warmups={self.warmups} repeats={self.repeats} "
            f"graph_warmup_ms={self.graph_warmup_ms} batches={sizes}",
            flush=True,
        )


def launches_for(median_ms):
    if median_ms >= 1:
        return 1
    if median_ms >= 0.25:
        return 4
    return 32


def control_drift(controls, anchor):
    """Return all controls more than 1% from the stored GPU timing anchor."""
    from statistics import median

    return [
        {"control": name, "change_pct": (value / anchor[name]["median_ms"] - 1) * 100}
        for name, row in controls.items()
        for value in (median(row["samples_ms"]),)
        if abs(value / anchor[name]["median_ms"] - 1) > 0.01
    ]


INVALID_OUTPUTS = {
    "mismatch",
    "failed",
    "xpass",
    "fixture changed",
    "unverified change",
}
FIXTURE_KEYS = ("geometry_sha256", "input_sha256")
INDEX_KEYS = (*FIXTURE_KEYS, "index_sha256")


def adapter_results(name, geometry, jobs, options, **kwargs):
    from benchmarks.adapters import native, sengi, warp

    if name == "sengi":
        return sengi.execute(geometry, jobs, options, **kwargs)
    if name == "warp":
        return warp.execute(geometry, jobs, options, **kwargs)
    return native.execute(name, geometry, jobs, options)


def comparable(a, b):
    fields = (
        "device",
        "timing_scope",
        "instrumentation",
        "launches",
        "warmups",
        "graph_warmup_ms",
        "repeats",
    )
    return all(key in a and a[key] == b.get(key) for key in fields)
