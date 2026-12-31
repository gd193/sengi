"""CUDA visibility, per-device reservations and clock telemetry."""

import csv
import ctypes
import fcntl
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path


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
    }.items():
        os.environ.setdefault(name, str(path))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _smi(query, uuid=None):
    command = ["nvidia-smi", query, "--format=csv,noheader,nounits"]
    if uuid:
        command.extend(["-i", uuid])
    return subprocess.check_output(command, text=True).strip()


def visible_gpus():
    # Resolve CUDA ordinals in a fresh process. Initializing CUDA here would
    # freeze the caller's mask before we narrow it to a single UUID.
    probe = subprocess.check_output([sys.executable, "-m", "benchmarks.gpu"], text=True)
    visible, toolkit = json.loads(probe)
    if not visible:
        raise ValueError("no visible CUDA GPUs")
    fields = ("index", "uuid", "name", "driver_version", "compute_cap")
    rows = _smi("--query-gpu=" + ",".join(fields))
    by_uuid = {}
    for row in csv.reader(rows.splitlines(), skipinitialspace=True):
        info = dict(zip(fields, row, strict=True))
        index = info.pop("index")
        by_uuid[info["uuid"]] = (index, info | {"cuda_toolkit": toolkit})
    return [by_uuid[uuid] for uuid in visible if uuid in by_uuid]


def _compute_pids(uuid):
    return {pid.strip() for pid in _smi("--query-compute-apps=pid", uuid).splitlines()}


def _idle(uuid):
    pids = _compute_pids(uuid)
    if pids - {str(os.getpid())}:
        return False
    # A caller such as pytest can already own a context on this device.
    return bool(pids) or _smi("--query-gpu=utilization.gpu", uuid) == "0"


@dataclass(frozen=True)
class Reservation:
    index: str
    hardware: dict
    fd: int

    @property
    def uuid(self):
        return self.hardware["uuid"]


@contextmanager
def reserve_gpu(selector, *, eligible=None, reason="incompatible"):
    root = work_root() / "gpu-locks"
    root.mkdir(parents=True, exist_ok=True)
    skipped = []
    for index, info in visible_gpus():
        uuid = info["uuid"]
        if selector is not None and selector not in (index, uuid):
            continue
        if eligible and not eligible(info):
            skipped.append(f"{uuid} {reason}")
            continue
        with (root / f"{uuid}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                skipped.append(f"{uuid} locked")
                continue
            if not _idle(uuid):
                skipped.append(f"{uuid} busy")
                continue
            print(f"Reserved GPU {index} {info['name']} {uuid}", flush=True)
            yield Reservation(index, info, lock.fileno())
            return
    detail = (
        ", ".join(skipped) or f"{selector or 'GPU'} unavailable under CUDA visibility"
    )
    raise ValueError(f"no eligible idle GPU: {detail}")


def verify_device(uuid):
    import warp as wp

    devices = [d.uuid for d in wp.get_cuda_devices()]
    if devices != [uuid]:
        raise ValueError(f"expected only {uuid}, Warp sees {devices}")
    # A non-cooperating process could have arrived since the reservation,
    # particularly while a long code generation pass ran on a second card.
    if _compute_pids(uuid) - {str(os.getpid())}:
        raise ValueError(f"another compute process is using {uuid}")


@contextmanager
def selected_device(selector):
    with reserve_gpu(selector) as gpu:
        original = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
        try:
            verify_device(gpu.uuid)
            yield gpu.hardware
        finally:
            if original is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = original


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


if __name__ == "__main__":
    import warp as wp

    # The startup banner queries device memory, creating contexts before locking.
    wp.config.log_level = wp.LOG_WARNING
    print(
        json.dumps(
            ([d.uuid for d in wp.get_cuda_devices()], wp.get_cuda_toolkit_version())
        )
    )
