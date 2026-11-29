"""Static checks for the architecture rules in AGENTS.md.

Generic code (everything under ``src/sengi`` outside ``primitives/``) must
not depend on, detect, or probe concrete primitive providers, and packages
must not form new import cycles. Fix a failure in the owning layer; do not
extend the baselines below. Baseline entries are known violations scheduled
for removal and must be deleted as soon as they are fixed.
"""
from __future__ import annotations

import ast
from collections import Counter
from functools import cache
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "sengi"
PROVIDER_PACKAGE = "primitives"

# Built-in provider modules. Shared primitive infrastructure (spec, device,
# packing, geometry, data, items) stays importable from generic code.
PROVIDER_MODULES = frozenset({
    "sengi.primitives.points", "sengi.primitives.segments", "sengi.primitives.triangles",
    "sengi.primitives.segment_boundary", "sengi.primitives.triangle_boundary",
    "sengi.primitives.triangle_frames", "sengi.primitives.crossings", "sengi.primitives.region",
})
# Concrete built-in types exported from shared primitive modules.
PROVIDER_NAME_PREFIXES = ("Point", "Segment", "Triangle")
SHARED_TYPE_MODULES = frozenset({"sengi.primitives", "sengi.primitives.data", "sengi.primitives.items"})
# Names that refer to a provider or its bound operations in generic code.
PROVIDER_ROOTS = frozenset({"primitive", "ops"})

# Known violations: (file, rule, detail) -> occurrences. Each group names the
# planned change that removes it.
VIOLATION_BASELINE: dict[tuple[str, str, str], int] = {
    # Capability protocols and instance records resolved by the contracts resolver.
    ("src/sengi/boundary/data.py", "attribute-probe", "getattr(primitive, 'boundary_adapter')"): 1,
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'normal_sides')"): 1,
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'segment_endpoints')"): 1,
    ("src/sengi/queries/rays.py", "attribute-probe", "getattr(primitive, 'intersect')"): 2,
    ("src/sengi/queries/region.py", "attribute-probe", "getattr(primitive, 'region_policy')"): 1,
    ("src/sengi/warp/launch.py", "attribute-probe", "getattr(self.primitive, 'name')"): 1,
    # Non-capability probes: NearestOps fields, native providers, policy inputs, Warp structs.
    ("src/sengi/queries/knn.py", "attribute-probe", "getattr(ops, 'score_at')"): 1,
    ("src/sengi/queries/nearest.py", "attribute-probe", "getattr(ops, 'point_at')"): 1,
    ("src/sengi/queries/nearest.py", "attribute-probe", "getattr(ops, 'score_at')"): 1,
    ("src/sengi/queries/output.py", "attribute-probe", "getattr(ops, 'point_at')"): 2,
    ("src/sengi/queries/radius.py", "attribute-probe", "getattr(ops, 'point_at')"): 1,
    ("src/sengi/queries/radius.py", "attribute-probe", "getattr(ops, 'score_at')"): 1,
    ("src/sengi/warp/native.py", "attribute-probe", "getattr(provider, 'native')"): 1,
    ("src/sengi/metrics/specialization.py", "attribute-probe", "hasattr(predicate, 'bind')"): 1,
    ("src/sengi/queries/robin_radius.py", "attribute-probe", "getattr(metric, 'bind_robin')"): 1,
    ("src/sengi/queries/robin_radius.py", "attribute-probe", "hasattr(ops, 'bind')"): 1,
    ("src/sengi/bvh/traversal/policy.py", "attribute-probe", "getattr(State, 'vars')"): 1,
    ("src/sengi/queries/radius.py", "attribute-probe", "getattr(State, 'vars')"): 1,
    ("src/sengi/queries/results.py", "attribute-probe", "hasattr(self.result_type, 'ctype')"): 1,
    ("src/sengi/queries/results.py", "attribute-probe", "hasattr(self.result_type, 'vars')"): 1,
    ("src/sengi/bvh/tree.py", "attribute-probe", "getattr(tree, 'root')"): 1,
    # Euclidean capability: one EuclideanOps instance holding its specializations.
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'bind_fused_euclidean')"): 1,
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'closest_euclidean')"): 1,
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'closest_euclidean_at')"): 1,
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'score_euclidean_at')"): 1,
    ("src/sengi/queries/nearest.py", "attribute-probe", "getattr(ops, 'bind_fused')"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.bounds_of_item is item_bounds"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.closest_euclidean is closest"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.closest_euclidean_at is closest_at"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.data_type is Data"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.host_bounds is host_bounds"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.host_pack is host_pack"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.item_type is Item"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.load is load"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.point_type is Vec"): 1,
    ("src/sengi/primitives/triangles.py", "identity-check", "primitive.score_euclidean_at is score_at"): 1,
    # One hint record replaces point_bounds, group_leaves, and cache_nearest_bounds.
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'cache_nearest_bounds')"): 1,
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'group_leaves')"): 1,
    ("src/sengi/metrics/nearest.py", "attribute-probe", "getattr(primitive, 'point_bounds')"): 2,
    ("src/sengi/queries/rays.py", "attribute-probe", "getattr(primitive, 'group_leaves')"): 1,
    # Benchmark-backed ray spilling rule.
    ("src/sengi/queries/rays.py", "identity-check", "ops.intersect is getattr(primitive, 'intersect', None)"): 1,
    # Declared indexed connectivity for boundary packing.
    ("src/sengi/boundary/indexed.py", "attribute-probe", "getattr(data, 'indices')"): 1,
    ("src/sengi/boundary/indexed.py", "attribute-probe", "hasattr(geometry, 'indices')"): 1,
}

# Cross-package import edges that already lie on an import cycle.
CYCLE_EDGE_BASELINE: frozenset[tuple[str, str]] = frozenset({
    ("boundary", "bvh"), ("boundary", "metrics"), ("boundary", "primitives"), ("boundary", "warp"),
    ("bvh", "boundary"), ("bvh", "warp"),
    ("metrics", "bvh"), ("metrics", "warp"),
    ("primitives", "boundary"), ("primitives", "bvh"), ("primitives", "metrics"),
    ("primitives", "queries"), ("primitives", "warp"),
    ("queries", "boundary"), ("queries", "bvh"), ("queries", "metrics"),
    ("queries", "primitives"), ("queries", "warp"),
    ("warp", "bvh"),
})


def _module_name(path: Path) -> str:
    parts = path.relative_to(SOURCE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _resolve(path: Path, level: int, module: str | None) -> str:
    if level == 0:
        return module or ""
    package = _module_name(path).split(".")
    if path.name != "__init__.py":
        package = package[:-1]
    base = package[:len(package) - level + 1]
    return ".".join([*base, module] if module else base)


@cache
def _sources() -> tuple[tuple[Path, ast.Module], ...]:
    return tuple((path, ast.parse(path.read_text(), filename=str(path)))
                 for path in sorted(SOURCE.rglob("*.py")))


def _package(path: Path) -> str | None:
    parts = path.relative_to(SOURCE).parts
    return parts[0] if len(parts) > 1 else None


def _imports(path: Path, tree: ast.Module):
    """Yield (module, imported name or None) for every import, including local ones."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, None
        elif isinstance(node, ast.ImportFrom):
            module = _resolve(path, node.level, node.module)
            for alias in node.names:
                yield module, alias.name


def _refers_to_provider(node: ast.expr) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
        return bool(node.args) and _refers_to_provider(node.args[0])
    if isinstance(node, ast.Attribute):
        if node.attr == "primitive":
            return True
        return _refers_to_provider(node.value)
    return isinstance(node, ast.Name) and node.id in PROVIDER_ROOTS


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _string_operand(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    return isinstance(node, (ast.Tuple, ast.List, ast.Set)) and any(map(_string_operand, node.elts))


def _violations(path: Path, tree: ast.Module):
    generic = _package(path) != PROVIDER_PACKAGE
    if generic:
        for module, name in _imports(path, tree):
            if module in PROVIDER_MODULES or f"{module}.{name}" in PROVIDER_MODULES:
                yield "provider-import", module if name is None else f"{module}.{name}"
            elif module in SHARED_TYPE_MODULES and name and name.startswith(PROVIDER_NAME_PREFIXES):
                yield "provider-import", f"{module}.{name}"
    for node in ast.walk(tree):
        if (generic and isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("getattr", "hasattr") and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            yield "attribute-probe", f"{node.func.id}({ast.unparse(node.args[0])}, {node.args[1].value!r})"
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        for op, left, right in zip(node.ops, operands, operands[1:]):
            pair = (left, right)
            if (generic and isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn))
                    and any(isinstance(side, ast.Attribute) and side.attr == "name" for side in pair)
                    and any(map(_string_operand, pair))):
                yield "name-dispatch", ast.unparse(node)
            if (isinstance(op, (ast.Is, ast.IsNot)) and not any(map(_is_none, pair))
                    and any(map(_refers_to_provider, pair))):
                yield "identity-check", f"{ast.unparse(left)} {'is' if isinstance(op, ast.Is) else 'is not'} {ast.unparse(right)}"


def current_violations() -> Counter[tuple[str, str, str]]:
    return Counter((str(path.relative_to(SOURCE.parents[1])), rule, detail)
                   for path, tree in _sources() for rule, detail in _violations(path, tree))


def package_edges() -> set[tuple[str, str]]:
    edges = set()
    for path, tree in _sources():
        source = _package(path)
        for module, name in _imports(path, tree):
            parts = module.split(".")
            if parts[0] != "sengi":
                continue
            # "from sengi import bvh" names the package through the imported name.
            target = parts[1] if len(parts) > 1 else name
            if source and target and target != source and (SOURCE / target).is_dir():
                edges.add((source, target))
    return edges


def cycle_edges() -> set[tuple[str, str]]:
    edges = package_edges()
    graph: dict[str, set[str]] = {}
    for a, b in edges:
        graph.setdefault(a, set()).add(b)

    def reaches(start: str, goal: str) -> bool:
        seen, stack = set(), [start]
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(graph.get(node, ()))
        return False

    return {(a, b) for a, b in edges if reaches(b, a)}


def _format(entries) -> str:
    return "\n".join(f"  {entry!r}" for entry in sorted(entries))


def test_generic_code_does_not_depend_on_providers():
    """AGENTS.md invariants 1-3: provider-blind generic code, declared capabilities,
    and fast paths keyed on declarations instead of function identity."""
    actual = current_violations()
    baseline = Counter(VIOLATION_BASELINE)
    new = actual - baseline
    fixed = baseline - actual
    assert not new, ("new architecture violations; move the logic to its owning layer "
                     "or declare the capability (see AGENTS.md):\n" + _format(new.elements()))
    assert not fixed, ("violations fixed; remove these entries from VIOLATION_BASELINE:\n"
                       + _format(fixed.elements()))


def test_no_new_package_import_cycles():
    """AGENTS.md: dependencies point from providers to generic code to contracts."""
    actual = cycle_edges()
    new = actual - CYCLE_EDGE_BASELINE
    fixed = CYCLE_EDGE_BASELINE - actual
    assert not new, ("new cross-package imports that close an import cycle; depend on a "
                     "lower layer or move the shared type down:\n" + _format(new))
    assert not fixed, ("cycle edges removed; delete them from CYCLE_EDGE_BASELINE:\n"
                       + _format(fixed))


def test_rules_detect_known_patterns():
    """Guard the checker itself against silently matching nothing."""
    path = SOURCE / "queries" / "example.py"
    tree = ast.parse(
        "from sengi.primitives.triangles import Triangles\n"
        "from sengi.primitives import Points\n"
        "from ..primitives.items import TriangleItem3\n"
        "flag = getattr(primitive, 'group_leaves', False)\n"
        "if primitive.name == 'triangles': pass\n"
        "fast = ops.intersect is getattr(primitive, 'intersect', None)\n"
        "ok = primitive.intersect is None\n"
        "values = [getattr(tree, field) for field in fields]\n"
    )
    found = Counter(rule for rule, _ in _violations(path, tree))
    assert found == Counter({"provider-import": 3, "attribute-probe": 2,
                             "name-dispatch": 1, "identity-check": 1})
    provider = SOURCE / PROVIDER_PACKAGE / "example.py"
    assert [rule for rule, _ in _violations(provider, tree)] == ["identity-check"]
