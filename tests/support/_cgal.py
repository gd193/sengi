"""Build and cache the test-only exact geometry reference independently of Sengi."""

import json
import os
import struct
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from benchmarks.gpu import cache_root
from benchmarks.results import array_digest, digest, file_hash
from benchmarks.storage import read_record, save_record


@lru_cache
def executable():
    root = cache_root() / "cgal"
    root.mkdir(exist_ok=True, parents=True)
    prefix = Path(sys.prefix)
    override = os.getenv("CGAL_INCLUDE_DIR")
    paths = (
        (Path(override),)
        if override is not None
        else (Path("/usr/include"), prefix / "include", root / "usr/include")
    )
    include = next((p for p in paths if (p / "CGAL/version.h").is_file()), None)
    if include is None:
        if override is not None:
            raise RuntimeError(f"CGAL_INCLUDE_DIR={override!r} lacks CGAL/version.h")
        raise RuntimeError(
            "CGAL headers required for geometry tests. See docs/correctness.md"
        )
    print(f"CGAL headers at {include.resolve()}", file=sys.stderr)
    source = Path(__file__).with_name("cgal.cpp")
    compiler = os.getenv("CXX", "g++")
    flags = [
        "-std=c++17",
        "-O2",
        "-frounding-math",
        "-ffp-contract=off",
        f"-I{include}",
        f"-I{prefix}/include",
        f"-L{prefix}/lib",
        f"-Wl,-rpath,{prefix}/lib",
    ]
    key = digest(
        [
            file_hash(source),
            file_hash(include / "CGAL/version.h"),
            flags,
            compiler,
            subprocess.check_output([compiler, "--version"], text=True),
        ]
    )
    target = root / key
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            binary = Path(tmp) / "oracle"
            subprocess.run(
                [compiler, *flags, str(source), "-lmpfr", "-lgmp", "-o", str(binary)],
                check=True,
                timeout=240,
            )
            binary.replace(target)
    return target, file_hash(target)


def reference(vertices, faces, mode, inputs, *, k=1, half_open=False, cache=None):
    """Return one JSON-compatible record per input. The C++ reader consumes native FP32."""
    exe, binary = executable()
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    if v.ndim != 2 or f.ndim != 2 or v.shape[1] != 3 or f.shape[1] != 3 or k < 1:
        raise ValueError("expected indexed 3D triangles and positive k")
    n = len(next(iter(inputs.values())))
    # Keep one invocation bounded on dense meshes. Each chunk has its own
    # content hash so an interruption does not discard earlier exact work.
    batch = max(1, 8_000_000 // max(len(f), 1))
    if n > batch:
        result = []
        for start in range(0, n, batch):
            part = {name: a[start : start + batch] for name, a in inputs.items()}
            result.extend(
                reference(v, f, mode, part, k=k, half_open=half_open, cache=cache)
            )
        return result
    fields = {
        "ray": ("origins", "directions", "min_t", "max_t"),
        "classify": ("points",),
        "box": ("lower", "upper"),
        "nearest": ("points", "radii"),
        "ball": ("points", "radii"),
        "robin": ("points", "radii"),
        "silhouette": ("points", "radii"),
    }[mode]
    floats = np.column_stack([inputs[name] for name in fields]).astype(np.float32)
    if mode == "ray":
        excluded = inputs.get("excluded", np.full(n, -1, np.int32))
        extra = np.column_stack((excluded, np.full(n, half_open))).astype(np.int32)
    elif mode in ("nearest", "ball"):
        extra = np.full((n, 1), k, np.int32)
    else:
        extra = np.empty((n, 0), np.int32)
    rows = np.column_stack((floats.view(np.int32), extra))
    key = digest(
        [
            binary,
            file_hash(Path(__file__)),
            mode,
            array_digest({"vertices": v, "faces": f, "rows": rows}),
        ]
    )
    dest = (cache if cache is not None else cache_root() / "exact") / (key + ".json")
    if not dest.exists():
        payload = (
            struct.pack("=iii", len(v), len(f), n)
            + v.tobytes()
            + f.tobytes()
            + rows.tobytes()
        )
        data = subprocess.run(
            [exe, mode], input=payload, stdout=subprocess.PIPE, timeout=600, check=True
        )
        result = [json.loads(row) for row in data.stdout.splitlines()]
        if len(result) != n:
            raise ValueError("incomplete CGAL result")
        save_record(dest, {"rows": result})
    return read_record(dest)["rows"]
