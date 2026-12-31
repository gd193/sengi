"""Bounded evidence directories and integrity-checked checkpoints."""

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.gpu import work_root

GIB = 1 << 30
SNAPSHOT_LIMIT = 2 * GIB
BASELINE_LIMIT = GIB
GROUP_BYTES = 64 << 20
_active = ContextVar("benchmark_budget", default=None)


def default_output(suite):
    if suite == "correctness":
        return work_root() / "snapshots" / "fp32"
    return (
        work_root() / "runs" / suite / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    )


@contextmanager
def budget(root, limit):
    root = root.resolve()
    used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if used > limit:
        raise ValueError(f"{root} already exceeds the {limit} byte storage budget")
    token = _active.set([root, limit - used])
    try:
        yield
    finally:
        _active.reset(token)


def reserve(path, size):
    state = _active.get()
    if state is not None and path.resolve().is_relative_to(state[0]):
        if size > state[1]:
            raise ValueError(f"storage budget exhausted writing {path}")
        state[1] -= size - (path.stat().st_size if path.exists() else 0)


def batch_bytes(case):
    width = (
        case.parameters.get("max_hits", 16)
        if case.query == "all_hits"
        else (case.parameters.get("k", 4) if case.query == "knn" else 1)
    )
    return case.batch_size * (64 + 8 * width)


def preflight(root, cases, limit, *, device=None):
    """Estimate peak space before timing. Never tile a batch."""
    peak = max((batch_bytes(case) for case in cases), default=0)
    peak = max(peak, GROUP_BYTES)
    scratch = 2 * peak + (128 << 20)
    host = 8 * peak
    gpu = 3 * peak + GIB
    print(
        f"Estimated peak bytes: GPU {gpu:,}, host {host:,}, scratch {scratch:,}, evidence limit {limit:,}"
    )
    root.mkdir(exist_ok=True, parents=True)
    tmp = Path(tempfile.gettempdir())
    if shutil.disk_usage(root).free < limit or shutil.disk_usage(tmp).free < scratch + (
        limit if root.stat().st_dev == tmp.stat().st_dev else 0
    ):
        raise ValueError("insufficient space for benchmark evidence and scratch")
    memory = Path("/proc/meminfo")
    available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if memory.is_file():
        available = next(
            (
                int(line.split()[1]) * 1024
                for line in memory.read_text().splitlines()
                if line.startswith("MemAvailable:")
            ),
            available,
        )
    if host > available:
        raise ValueError("insufficient available host memory for a complete batch")
    if device is not None:
        import warp as wp

        if wp.get_device(device).free_memory < gpu:
            raise ValueError("insufficient free device memory for a complete batch")


def save_record(path, value, *, context=None):
    from benchmarks.results import digest, write_json

    write_json(path, dict(value, record_sha256=digest([path.name, context, value])))


def read_record(path, *, context=None):
    from benchmarks.results import digest

    data = json.loads(path.read_text())
    if data.pop("record_sha256", None) != digest([path.name, context, data]):
        raise ValueError(f"corrupt benchmark record: {path}")
    return data
