"""Conservatively select pytest files from Python imports and native includes."""

import ast
import re
from collections import defaultdict, deque

from benchmarks.ledger import ROOT, git

_HEADER = {".h", ".hpp", ".cuh", ".inl"}


def _affected(base, root):
    tracked = git("diff", "--name-only", "--no-renames", "-z", base, "--", root=root).split("\0")
    untracked = git("ls-files", "--others", "--exclude-standard", "-z", root=root).split("\0")
    return set(filter(None, tracked + untracked))


def _modules(root):
    modules = {}
    for folder in ("src/sengi", "tests", "benchmarks"):
        for path in (root / folder).rglob("*.py"):
            parts = path.relative_to(root).with_suffix("").parts
            if parts[0] == "src":
                parts = parts[1:]
            if parts[-1] == "__init__":
                parts = parts[:-1]
            modules[".".join(parts)] = path
    return modules


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                prefix = package.split(".")
                host = ".".join(prefix[:len(prefix) - node.level + 1])
                module = ".".join(filter(None, (host, node.module)))
            else:
                module = node.module
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Literal import_module() paths and Warp native declarations can be
            # nested inside factories or passed via capability records.
            if re.fullmatch(r"(?:sengi|benchmarks|tests)\.[\w.]+", node.value):
                yield node.value


def select_tests(base=None, root=ROOT):
    base = base or git("merge-base", "HEAD", "main", root=root)
    changed = _affected(base, root)
    modules = _modules(root)
    tests = {str(path.relative_to(root)) for path in (root / "tests").rglob("test_*.py")}
    chosen = {"tests/test_architecture.py"}
    headers = defaultdict(set)
    dependents = defaultdict(set)
    known = set()
    for folder in ("src/sengi", "tests", "benchmarks"):
        for path in (root / folder).rglob("*"):
            if path.suffix in _HEADER:
                headers[path.name].add(str(path.relative_to(root)))
    for paths in headers.values():
        for name in paths:
            known.add(name)
            source = (root / name).read_text()
            for included in re.findall(r'#\s*include\s*[<"]([^">]+)[">]', source):
                for header in headers.get(included.rsplit("/", 1)[-1], ()):
                    dependents[header].add(name)
    for module, path in modules.items():
        name = str(path.relative_to(root))
        known.add(name)
        try:
            tree = ast.parse(path.read_bytes(), filename=name)
        except SyntaxError:
            return sorted(tests)
        package = module if path.stem == "__init__" else module.rpartition(".")[0]
        for target in _imports(tree, package):
            if target in modules:
                dependents[str(modules[target].relative_to(root))].add(name)
        # Header declarations include direct and transitive paths. Matching a
        # shared basename to every declaration keeps ambiguous includes safe.
        for value in (node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                      and isinstance(node.value, str)):
            if value.rsplit("/", 1)[-1] in headers:
                for header in headers[value.rsplit("/", 1)[-1]]:
                    dependents[header].add(name)
        if path.stem == "conftest" and name in changed:
            return sorted(tests)

    pending = deque()
    for path in changed:
        if path.endswith((".md", ".rst")):
            continue
        if path.endswith(".pyi") and path[:-1] in known:
            path = path[:-1]
        if path not in known or (path not in tests and not dependents[path]):
            return sorted(tests)
        pending.append(path)
    seen = set()
    while pending:
        path = pending.popleft()
        if path in seen:
            continue
        seen.add(path)
        if path in tests:
            chosen.add(path)
        pending.extend(dependents[path])
    return sorted(chosen)


def print_tests(base):
    print("\n".join(select_tests(base)))
    return 0
