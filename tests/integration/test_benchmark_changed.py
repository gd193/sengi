from subprocess import run

from benchmarks import changed, ledger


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


def test_incremental_scope_uses_kernel_and_fixture_identity():
    previous = {
        "cases": {cid: {"input_sha256": "same"} for cid in ("same", "inputs", "kernel")},
        "codegen": {
            "cases": {"same": "original", "inputs": "original", "kernel": "original"},
            "kernels": {"original": ["original instructions"]},
        },
    }
    candidate = {
        "cases": {"same": "renamed", "inputs": "renamed", "kernel": "changed", "new": "renamed"},
        "kernels": {"renamed": ["original instructions"], "changed": ["new instructions"]},
        "plan": dict.fromkeys(("same", "inputs", "kernel", "new"), {}),
    }
    inputs = {cid: {"input_sha256": "same"} for cid in candidate["plan"]}
    inputs["inputs"]["input_sha256"] = "changed"
    retime, same_inputs = changed._case_scope(previous, candidate, inputs)
    assert retime.keys() == {"inputs", "kernel", "new"}
    assert same_inputs == {"same", "kernel"}


def test_incremental_reuses_only_matching_reference_binaries(monkeypatch, tmp_path):
    from benchmarks.adapters import native

    def execution_identity(name, primitive, binaries):
        binary = "same" if name == "cubql" else "new"
        return {"binary_sha256": binary}

    monkeypatch.setattr(native, "execution_identity", execution_identity)
    old = {"metadata": {"binary_sha256": "same"}, "median_ms": 1.0, "outputs": "hash"}
    previous = {"cases": {"case": {"references": {"cubql": old, "fcpw": old}}}}
    plan = {"case": {"primitive": "triangles", "references": ["cubql", "fcpw"]}}
    refresh, inherited, _ = changed._reference_scope(plan, previous, {"case"}, tmp_path, "")
    assert refresh == {"case": ["fcpw"]}
    assert inherited == {"case": {"cubql": old}}
    refresh, inherited, _ = changed._reference_scope(plan, previous, set(), tmp_path, "")
    assert refresh == {"case": ["cubql", "fcpw"]}
    assert inherited == {}


def test_carried_output_survives_removal_of_the_source_baseline(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    original = source / "arrays" / "hash.npz"
    _write(source, "arrays/hash.npz", "output")
    row = changed._copy_measurement({"outputs": "hash", "source_baseline": "origin"}, source, target, True)
    original.unlink()
    assert row["source_baseline"] == "origin"
    assert (target / "arrays" / "hash.npz").read_text() == "output"
