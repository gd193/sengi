"""Look up benchmark and test records for the exact working source tree."""

import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.gpu import gpu_environment, work_root
from benchmarks.results import digest

TOOL_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path.cwd().resolve()
PACKAGES = ("numpy", "jax", "jaxlib", "warp-lang", "trimesh", "pytest")


def git(*args, root=ROOT, env=None):
    return subprocess.check_output(["git", "-C", str(root), *args], env=env, text=True).strip()


def tree_hash(root=ROOT):
    with TemporaryDirectory() as temporary:
        index = Path(temporary) / "index"
        env = os.environ | {"GIT_INDEX_FILE": str(index)}
        # Import paths, modes and staged blobs, without stat data or index flags.
        tracked = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--stage", "-z"]
        )
        subprocess.run(
            ["git", "-C", str(root), "update-index", "-z", "--index-info"],
            input=tracked, env=env, check=True,
        )
        git("-c", "core.ignoreStat=false", "add", "--sparse", "-A", root=root, env=env)
        return git("write-tree", root=root, env=env)


def environment():
    return {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {package: importlib.metadata.version(package) for package in PACKAGES},
        "gpu0": gpu_environment(0),
        "gpu1": gpu_environment(1),
    }


def test_environment():
    import jax
    import warp as wp

    return {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {package: importlib.metadata.version(package) for package in PACKAGES},
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "visible_cuda_devices": [device.uuid for device in wp.get_cuda_devices()],
        "cuda_driver": wp.get_cuda_driver_version(),
        "cuda_toolkit": wp.get_cuda_toolkit_version(),
    }


def record_path(root=ROOT, *, suite_env):
    return work_root() / "sengi-ledger" / tree_hash(root) / digest(suite_env)


def lookup():
    path = work_root() / "sengi-ledger" / tree_hash()
    print(path)
    for record in sorted(path.rglob("*.json")):
        print(record.relative_to(path))
        data = json.loads(record.read_text())
        if summary := data.get("summary"):
            print(json.dumps(summary, sort_keys=True))
    return 0
