from pathlib import Path
from subprocess import run

from benchmarks import changed, ledger, targeted


def test_regression_requires_three_independent_medians():
    base = {"median_ms": 1.0, "mad_ms": 0.05}
    assert changed._verdict(base, {"run_medians_ms": [1.2, 1.2]}) == "same"
    assert changed._verdict(base, {"run_medians_ms": [1.2, 1.2, 1.07]}) == "same"
    assert changed._verdict(base, {"run_medians_ms": [1.2, 1.2, 1.2]}) == "regression"
    assert changed._verdict(base, {"run_medians_ms": [0.8, 0.8, 0.8]}) == "faster"


def _write(root, name, content=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _git(root, *args):
    run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=root, check=True, capture_output=True,
    )


def test_ledger_hashes_worktree_without_changing_user_index(tmp_path):
    _git(tmp_path, "init")
    _write(tmp_path, ".gitignore", "ignored\n")
    _write(tmp_path, "tracked", "a")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "fixture")
    before = ledger.tree_hash(tmp_path)
    index = (tmp_path / ".git/index").read_bytes()
    _write(tmp_path, "ignored", "ignored")
    assert ledger.tree_hash(tmp_path) == before
    _write(tmp_path, "untracked", "new")
    after = ledger.tree_hash(tmp_path)
    assert after != before
    _write(tmp_path, "tracked", "b")
    assert ledger.tree_hash(tmp_path) != after
    assert (tmp_path / ".git/index").read_bytes() == index


def test_targeting_follows_transitive_headers_and_imports(tmp_path):
    _git(tmp_path, "init")
    _write(tmp_path, "src/sengi/native/geometry.h")
    _write(tmp_path, "src/sengi/native/query.h", '#include "geometry.h"\n')
    _write(tmp_path, "src/sengi/query.py", 'native = package_headers("query.h")\n')
    _write(tmp_path, "tests/support.py", "from sengi import query\n")
    _write(tmp_path, "tests/test_query.py", "from tests import support\n")
    _write(tmp_path, "tests/test_unrelated.py")
    _write(tmp_path, "tests/test_architecture.py")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "fixture")
    _write(tmp_path, "src/sengi/native/geometry.h", "// touched\n")
    assert targeted.select_tests("HEAD", Path(tmp_path)) == [
        "tests/test_architecture.py", "tests/test_query.py",
    ]
