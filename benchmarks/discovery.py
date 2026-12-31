"""Discover affected specializations, fixtures and independent references."""

from pathlib import Path

from benchmarks.execution import Timing
from benchmarks.results import digest, file_hash


def protocol_identity():
    root = Path(__file__).parent
    return digest(
        [
            file_hash(root / name)
            for name in (
                "gpu.py",
                "changed_worker.py",
                "performance.py",
                "runner.py",
                "planner.py",
                "adapters/warp.py",
                "adapters/native.py",
                "processes.py",
                "timing.py",
                "execution.py",
                "controls.py",
                "adapters/sengi.py",
            )
        ]
    )


def _ordering_changed(before, after, cid):
    old, new = before["plan"][cid], after["plan"][cid]
    return old["ordering_sha256"] != new["ordering_sha256"]


def case_scope(previous, codegen, inputs):
    if inputs.keys() != codegen["plan"].keys():
        raise ValueError("incomplete fixture discovery")
    old_kernels = previous["codegen"]["kernels"]
    old_cases = previous["codegen"]["cases"]
    same_inputs = {
        cid
        for cid, fixture in inputs.items()
        if cid in previous["cases"]
        and all(
            previous["cases"][cid].get(key) == fixture[key]
            for key in ("geometry_sha256", "generator")
        )
    }
    changed = {
        cid: entry
        for cid, entry in codegen["plan"].items()
        if cid not in same_inputs
        or cid not in old_cases
        or _ordering_changed(previous["codegen"], codegen, cid)
        or previous["cases"][cid].get("index_sha256") != inputs[cid]["index_sha256"]
        or old_kernels[old_cases[cid]] != codegen["kernels"][codegen["cases"][cid]]
    }
    return changed, same_inputs


def reference_identities(plan, binaries, suite):
    from dataclasses import asdict

    from benchmarks.adapters import native

    settings = asdict(Timing(repeats=5, warmups=3))
    settings.pop("binaries")
    common = file_hash(suite / "benchmarks" / "execution.py")
    owners = {
        "warp": digest(
            [
                file_hash(suite / "benchmarks" / name)
                for name in ("adapters/warp.py", "timing.py")
            ]
        ),
        "native": file_hash(suite / "benchmarks" / "adapters" / "native.py"),
    }
    pairs = {
        (name, entry["primitive"])
        for entry in plan.values()
        for name in entry["references"]
    }
    identities = {}
    for name, primitive in sorted(pairs):
        binary = (
            {}
            if name == "warp"
            else native.execution_identity(name, primitive, binaries)
        )
        identities[name, primitive] = (
            digest(
                [
                    common,
                    owners["warp" if name == "warp" else "native"],
                    settings,
                    binary,
                ]
            )
            if binary is not None
            else None
        )
    return identities


def reference_identity(name, entry, identities):
    identity = identities[name, entry["primitive"]]
    if name == "warp" and identity and entry["ordering_sha256"]:
        return digest([identity, entry["ordering_sha256"]])
    return identity


def reference_scope(plan, previous, same_inputs, identities):
    refresh, inherited = {}, {}
    for cid, entry in plan.items():
        old = previous["cases"][cid]["references"] if cid in same_inputs else {}
        for name in entry["references"]:
            ref = old.get(name)
            identity = reference_identity(name, entry, identities)
            if (
                ref
                and identity
                and ref.get("identity") == identity
                and "output_sha256" in ref
            ):
                inherited.setdefault(cid, {})[name] = ref
            else:
                refresh.setdefault(cid, []).append(name)
    return refresh, inherited
