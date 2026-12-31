"""Host-only BVH bindings and contiguous NumPy storage."""
import ctypes as ct
import os
import platform
import shlex
import shutil
import subprocess
import sys
from functools import cache
from hashlib import sha256
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

_ROOT = Path(__file__).parent / "native"
_HEADERS = (_ROOT / "sah.h", _ROOT / "validate.h",
            _ROOT.parents[1] / "geometry/native/sah_measure.h")
SOURCES = (*_HEADERS, Path(__file__))
_I32 = np.ctypeslib.ndpointer(np.int32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
_F32 = np.ctypeslib.ndpointer(np.float32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))


def _check_validation(error, function, arguments):
    """The native validators reserve an empty diagnostic for allocation failure."""
    if error == b"":
        raise MemoryError("unable to allocate tree validation workspace")
    if error is not None:
        raise ValueError(error.decode())


@cache
def library():
    """Atomically publish a library keyed by its headers, toolchain and platform."""
    local = Path(sys.prefix) / "bin" / "c++"
    command = shlex.split(os.environ["CXX"]) if "CXX" in os.environ else [
        str(local) if local.is_file() else "c++"
    ]
    compiler = shutil.which(command[0]) if command else None
    if not compiler:
        raise RuntimeError("Host geometry requires a C++23 compiler. Set CXX to its path.")
    # Keep the FP32 bucket calculations and FP64 cost expressions in source order.
    command += ["-std=c++23", "-O", "-fno-fast-math", "-ffp-contract=off",
                "-fPIC", "-shared", "-pthread"]
    key = sha256(repr((platform.system(), platform.machine(), command, compiler,
                       Path(compiler).stat().st_mtime_ns)).encode())
    for path in SOURCES:
        key.update(path.name.encode())
        key.update(path.read_bytes())
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", ""))
    directory = (cache_home if cache_home.is_absolute() else Path.home() / ".cache") / "sengi"
    target = directory / f"bvh-{key.hexdigest()}.so"
    if not target.is_file():
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as tmp:
            output = Path(tmp) / target.name
            source = '#include "sah.h"\n#include "validate.h"\n'
            subprocess.run([*command, "-I", _ROOT, "-x", "c++", "-", "-o", output],
                           input=source, text=True, check=True)
            # Never unlink the inode another host may already have mapped over NFS.
            try:
                os.link(output, target)
            except FileExistsError:
                pass
    lib = ct.CDLL(str(target))
    lib.sah_build.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_int, _F32, _F32, _I32,
                              _F32, _F32, _I32, _I32, _I32, _I32, ct.c_int]
    lib.sah_build.restype = ct.c_int
    lib.validate_tree.argtypes = [ct.c_int, ct.c_int, _I32, _I32, _I32, _I32, _I32]
    lib.validate_bounds.argtypes = [ct.c_int, ct.c_int, _I32, _I32, _I32, _I32, _I32,
                                   _F32, _F32, _F32, _F32]
    for validate in (lib.validate_tree, lib.validate_bounds):
        validate.restype = ct.c_char_p
        validate.errcheck = _check_validation
    return lib


def _worker_count() -> int:
    """Respect CPU affinity, including noncontiguous scheduler allocations."""
    available = os.process_cpu_count() if sys.version_info >= (3, 13) else os.cpu_count()
    if sys.platform.startswith("linux"):
        allowed = len(os.sched_getaffinity(0))
        return min(allowed, available or allowed)
    return available or 1


class DepthExceeded(Exception):
    """An accepted split would cross the depth limit."""


def build_arrays(lo, hi, leaf_size, max_depth, measure):
    n = len(lo)
    if n == 0:
        raise ValueError("host tree builders require at least one primitive")
    if n >= 2**31:
        raise ValueError("primitive IDs must fit int32")
    leaf_size = min(n, index(leaf_size))
    if leaf_size <= 0:
        raise ValueError("leaf size must be a positive integer")
    if lo.shape != (n, 3) or hi.shape != lo.shape:
        raise ValueError("embedded bounds must have matching shape (N, 3)")
    lo, hi = (np.require(a, requirements=["C", "A"]) for a in (lo, hi))
    # Each nonempty leaf owns a disjoint range, so at most 2n-1 nodes.
    capacity = 1 if n <= leaf_size else 2 * n - 1
    bounds = [np.empty((capacity, 3), np.float32) for _ in range(2)]
    links = [np.empty(capacity, np.int32) for _ in range(4)]
    ids = np.empty(n, np.int32)
    count = library().sah_build(n, leaf_size, max_depth, _worker_count(), lo, hi,
                                ids, *bounds, *links, measure)
    if count == -1:
        raise DepthExceeded
    if count == -2:
        raise ValueError("Warp BVH node indices exceed the 31-bit packed payload")
    if count == -3:
        raise MemoryError("unable to allocate SAH construction workspace")
    if count <= 0:
        raise RuntimeError("SAH worker failed")
    return (*(a[:count] for a in (*bounds, *links)), ids, np.int32(0))
