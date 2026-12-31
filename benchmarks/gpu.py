"""GPU identity, clock telemetry and the timing queue."""

import ctypes
import fcntl
import os
import subprocess
from contextlib import contextmanager
from functools import cache, lru_cache
from pathlib import Path
from time import monotonic


def work_root():
    work = Path("/system/user/publicwork") / Path.home().name
    default = (
        work / "sengi-benchmarks"
        if work.is_dir()
        else Path(__file__).resolve().parents[1] / "output/benchmark-work"
    )
    return Path(os.environ.get("SENGI_WORK_ROOT", default)).expanduser().resolve()


def cache_root():
    return work_root() / "sengi-cache"


def cache_defaults():
    cache = cache_root()
    for name, path in {
        "WARP_CACHE_PATH": cache / "warp",
        "JAX_COMPILATION_CACHE_DIR": cache / "jax",
        "SENGI_ASSET_CACHE": cache / "assets",
        "SENGI_SAH_CACHE": cache / "sah",
        "TMPDIR": cache,
    }.items():
        os.environ.setdefault(name, str(path))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def gpu_environment(index):
    fields = ("uuid", "name", "driver_version", "compute_cap")
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=" + ",".join(fields),
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    return dict(zip(fields, result.split(", "), strict=True))


@lru_cache(maxsize=1)
def _nvml():
    api = ctypes.CDLL("libnvidia-ml.so.1")
    api.nvmlInit_v2.argtypes = []
    api.nvmlDeviceGetHandleByUUID.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    api.nvmlDeviceGetClockInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_uint),
    ]
    _check(api.nvmlInit_v2())
    return api


def _check(error):
    if error:
        raise ValueError(f"NVML clock telemetry failed with status {error}")


@cache
def _handle(uuid):
    uuid = str(uuid).removeprefix("GPU-")
    handle = ctypes.c_void_p()
    _check(
        _nvml().nvmlDeviceGetHandleByUUID(f"GPU-{uuid}".encode(), ctypes.byref(handle))
    )
    return handle


def sm_clock(uuid):
    frequency = ctypes.c_uint()
    _check(_nvml().nvmlDeviceGetClockInfo(_handle(uuid), 1, ctypes.byref(frequency)))
    return frequency.value


@contextmanager
def timing_queue():
    root = work_root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "sengi-gpu0.lock").open("a") as lock:
        started = monotonic()
        print("Waiting for GPU 0 timing lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"GPU 0 queue wait {monotonic() - started:.2f} s", flush=True)
        yield lock.fileno()
