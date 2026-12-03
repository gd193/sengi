"""Look up benchmark and test records for the exact working source tree."""

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.gpu import LAB, gpu_environment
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
        original = Path(git("rev-parse", "--path-format=absolute", "--git-path", "index", root=root))
        if original.is_file():
            shutil.copyfile(original, index)
        else:
            git("read-tree", "HEAD", root=root, env=env)
        git("add", "-A", root=root, env=env)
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


def record_path(root=ROOT, *, suite_env=None):
    return LAB / "sengi-ledger" / tree_hash(root) / digest(suite_env or environment())


def lookup():
    path = record_path()
    print(path)
    for record in sorted(path.rglob("*.json")):
        print(record.relative_to(path))
        data = json.loads(record.read_text())
        if summary := data.get("summary"):
            print(json.dumps(summary, sort_keys=True))
    return 0
