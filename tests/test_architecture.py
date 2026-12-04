"""Static checks for the architecture rules in AGENTS.md.

Generic code (everything under ``src/sengi`` outside ``primitives/``) must
not depend on, detect, or probe concrete primitive providers, and Python imports
and native includes must not form package cycles. Python source, stubs, tests,
and benchmarks must use public interfaces across Sengi package boundaries.
Fix failures in the owning layer. Baseline entries are known violations
scheduled for removal and must be deleted as soon as they are fixed.
"""
from __future__ import annotations

import ast
import re
from collections import ChainMap, Counter, defaultdict
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "sengi"
PROVIDER_PACKAGE = "primitives"

# Names that refer to a provider or its bound operations in generic code.
PROVIDER_ROOTS = frozenset({"primitive", "ops"})

# Known violations: (file, rule, detail) -> occurrences. Each group names the
# planned change that removes it.
VIOLATION_BASELINE: dict[tuple[str, str, str], int] = {}

CYCLE_EDGE_BASELINE: frozenset[tuple[str, str]] = frozenset()


def _module_name(path: Path) -> str:
    parts = path.relative_to(SOURCE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _resolve(path: Path, level: int, module: str | None) -> str:
    if level == 0:
        return module or ""
    return resolve_name("." * level + (module or ""), _package_name(path))


def _package_name(path: Path) -> str:
    name = _module_name(path)
    return name if path.stem == "__init__" else name.rpartition(".")[0]


@cache
def _sources(root: Path) -> tuple[tuple[Path, ast.Module], ...]:
    paths = {*root.rglob("*.py"), *root.rglob("*.pyi")}
    return tuple((path, ast.parse(path.read_text(), filename=str(path)))
                 for path in sorted(paths))


def _package(path: Path) -> str | None:
    parts = path.relative_to(SOURCE).parts
    return parts[0] if len(parts) > 1 else None


def _provider_module(module: str) -> bool:
    package = f"sengi.{PROVIDER_PACKAGE}"
    return module == package or module.startswith(f"{package}.")


def _argument(node: ast.Call, index: int, name: str) -> ast.expr | None:
    if len(node.args) > index:
        return node.args[index]
    return next((keyword.value for keyword in node.keywords if keyword.arg == name), None)


def _string(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _dynamic_target(path: Path, node: ast.Call, *, builtin: bool) -> str | None:
    """Resolve a dynamic import or the fixed prefix of an intra-package import."""
    name = _argument(node, 0, "name")
    literal = _string(name)
    if builtin:
        level = _argument(node, 4, "level")
        if literal is None:
            return None
        if level is None:
            return literal if all(k.arg is not None for k in node.keywords) else None
        if isinstance(level, ast.Constant) and type(level.value) is int and level.value >= 0:
            return _resolve(path, level.value, literal)
        return None
    if literal is not None:
        if not literal.startswith("."):
            return literal
        owner = _argument(node, 1, "package")
        package = _string(owner)
        if isinstance(owner, ast.Name):
            if owner.id == "__name__":
                package = _module_name(path)
            elif owner.id == "__package__":
                package = _package_name(path)
        return resolve_name(literal, package) if package else None
    # The lazy loader appends a dynamic suffix to its own absolute module name.
    if _package(path) and isinstance(name, ast.JoinedStr) and len(name.values) >= 2:
        base, separator = name.values[:2]
        if (isinstance(base, ast.FormattedValue) and isinstance(base.value, ast.Name)
                and base.value.id == "__name__" and base.conversion == -1 and base.format_spec is None
                and (_string(separator) or "").startswith(".")):
            return _module_name(path)
    return None


def _imports(path: Path, tree: ast.Module):
    """Yield (module, name, node), with no module for unresolved dynamic imports."""
    nodes = list(ast.walk(tree))
    importlib_names = {alias.asname or alias.name for node in nodes if isinstance(node, ast.Import)
                       for alias in node.names if alias.name == "importlib"}
    import_module_names = {alias.asname or alias.name for node in nodes
                           if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "importlib"
                           for alias in node.names if alias.name == "import_module"}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, None, node
        elif isinstance(node, ast.ImportFrom):
            module = _resolve(path, node.level, node.module)
            for alias in node.names:
                yield module, alias.name, node
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "__import__":
                yield _dynamic_target(path, node, builtin=True), None, node
            elif (isinstance(func, ast.Name) and func.id in import_module_names
                  or isinstance(func, ast.Attribute) and func.attr == "import_module"
                  and isinstance(func.value, ast.Name) and func.value.id in importlib_names):
                yield _dynamic_target(path, node, builtin=False), None, node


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


_SPACE_PROPERTIES = {"dimension", "point_shape", "point_pair_shape"}
_GENERIC_PACKAGES = {"bvh", "queries", "metrics", "boundary", "warp", "jax"}
_SPACE_IMPORTS = {"sengi.geometry.space", "sengi.geometry.Space2", "sengi.geometry.Space3"}
_PRIVATE_ACCESS_PACKAGES = _GENERIC_PACKAGES | {"geometry", "util", PROVIDER_PACKAGE}
_NAMED_TUPLE_API = {"_replace", "_fields", "_asdict", "_make", "_field_defaults"}


def _private_name(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _interface_owner(reference: str) -> str | None:
    root, _, rest = reference.partition(".")
    package = rest.partition(".")[0]
    return package if root == "sengi" and package in _PRIVATE_ACCESS_PACKAGES else None


@cache
def _interface_classes(root: Path) -> tuple[set[str], set[str]]:
    """Collect qualified class names and direct NamedTuple declarations."""
    classes = set()
    named_tuples = set()
    for path, tree in _sources(root):
        named_tuple_bases = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "typing":
                named_tuple_bases.update(alias.asname or alias.name for alias in node.names
                                         if alias.name == "NamedTuple")
            elif isinstance(node, ast.Import):
                named_tuple_bases.update(f"{alias.asname or alias.name}.NamedTuple"
                                         for alias in node.names if alias.name == "typing")
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                name = f"{_module_name(path)}.{node.name}"
                classes.add(name)
                if any(ast.unparse(base) in named_tuple_bases for base in node.bases):
                    named_tuples.add(name)
    return classes, named_tuples


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _scope_nodes(body):
    for node in body:
        yield node
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            yield from _scope_nodes(child for child in ast.iter_child_nodes(node)
                                    if child not in node.body)
        elif isinstance(node, ast.Lambda):
            yield from _scope_nodes((node.args,))
        elif isinstance(node, _COMPREHENSIONS):
            # Python evaluates the first iterable before entering the comprehension.
            yield from _scope_nodes((node.generators[0].iter,))
        else:
            yield from _scope_nodes(ast.iter_child_nodes(node))


def _private_access(path: Path, tree: ast.Module):
    """Check statically attributable Python references at Sengi package boundaries.

    Follow lexical imports, simple aliases and explicitly typed receivers, plus
    instances of constructors declared in the source or stubs. Unknown and
    rebound names are treated conservatively. This is not a type checker:
    factory results, inferred member types, inherited access through subclasses,
    union and optional annotations, dynamic imports, reflective attributes,
    forwarded **kwargs and re-export ownership are not resolved.
    """
    in_source = path.is_relative_to(SOURCE)
    source = _package(path) if in_source else None
    if source in {"kd", "octree"}:
        return
    classes, named_tuples = _interface_classes(SOURCE)

    def crosses(reference):
        owner = _interface_owner(reference or "")
        return owner is not None and owner != source

    def scan(body, outer, parameters=(), *, class_body=False):
        nodes = tuple(_scope_nodes(body))
        bindings = outer.new_child()
        declarations = defaultdict(list)
        assignments = {}
        for node in nodes:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                assignments[node.target] = (node.annotation, True)
            elif isinstance(node, ast.Assign):
                assignments.update((target, (node.value, False)) for target in node.targets
                                   if isinstance(target, ast.Name))
        for arg in parameters:
            declarations[arg.arg].append((arg.annotation, True))
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name.split(".")[0]
                    declarations[alias.asname or name].append((alias.name if alias.asname else name, False))
                    if crosses(alias.name) and any(map(_private_name, alias.name.split("."))):
                        yield node.lineno, "private-import", alias.name
            elif isinstance(node, ast.ImportFrom):
                module = _resolve(path, node.level, node.module) if in_source or node.level == 0 else ""
                for alias in node.names:
                    reference = f"{module}.{alias.name}"
                    declarations[alias.asname or alias.name].append((reference, False))
                    if crosses(reference) and any(map(_private_name, reference.split("."))):
                        yield node.lineno, "private-import", reference
            elif isinstance(node, (*_FUNCTIONS, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                if node.name is not None:
                    declarations[node.name].append((None, False))
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                declarations[node.id].append(assignments.get(node, (None, False)))

        def reference(expr):
            """Return the qualified reference and whether it denotes an instance."""
            if isinstance(expr, ast.Name):
                return bindings.get(expr.id)
            if isinstance(expr, ast.Attribute):
                parent = reference(expr.value)
                if parent and not parent[1]:
                    return f"{parent[0]}.{expr.attr}", False
            if isinstance(expr, ast.Call):
                constructor = reference(expr.func)
                if constructor and not constructor[1] and constructor[0] in classes:
                    return constructor[0], True
            return None

        # Resolve unambiguous bindings to a fixed point so aliases can refer
        # to imports and typed receivers declared elsewhere in this scope.
        bindings.maps[0].update(dict.fromkeys(declarations))
        unresolved = {name: values[0] for name, values in declarations.items() if len(set(values)) == 1}
        while unresolved:
            resolved = []
            for name, (value, annotation) in unresolved.items():
                if annotation:
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        try:
                            value = ast.parse(value.value, mode="eval").body
                        except SyntaxError:
                            continue
                    if isinstance(value, ast.Subscript):
                        value = value.value
                origin = (value, False) if isinstance(value, str) else reference(value)
                if origin:
                    bindings[name] = (origin[0], True) if annotation else origin
                    resolved.append(name)
            if not resolved:
                break
            for name in resolved:
                del unresolved[name]

        def crosses_reference(expr):
            origin = reference(expr)
            return origin is not None and crosses(origin[0])

        for node in nodes:
            if isinstance(node, ast.Attribute) and _private_name(node.attr):
                origin = reference(node.value)
                if origin and crosses(origin[0]) and not (
                    origin[0] in named_tuples and node.attr in _NAMED_TUPLE_API
                ):
                    yield node.lineno, "private-attribute", ast.unparse(node)
            if isinstance(node, ast.Call) and (
                crosses_reference(node.func)
                or isinstance(node.func, ast.Attribute) and crosses_reference(node.func.value)
            ):
                for keyword in node.keywords:
                    if keyword.arg is not None and _private_name(keyword.arg):
                        yield node.lineno, "private-keyword", f"{ast.unparse(node.func)}({keyword.arg}=...)"
            if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
                args = node.args
                parameters = (*args.posonlyargs, *args.args, *args.kwonlyargs,
                              *(arg for arg in (args.vararg, args.kwarg) if arg is not None))
                body = (node.body,) if isinstance(node, ast.Lambda) else node.body
                yield from scan(body, outer if class_body else bindings, parameters)
            elif isinstance(node, ast.ClassDef):
                yield from scan(node.body, outer if class_body else bindings, class_body=True)
            elif isinstance(node, _COMPREHENSIONS):
                first, *rest = node.generators
                result = (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
                yield from scan((*result, first.target, *first.ifs, *rest),
                                outer if class_body else bindings)

    yield from scan(tree.body, ChainMap())


def _reads_dimension(node: ast.AST, aliases: set[str]) -> bool:
    return any((isinstance(child, ast.Name) and child.id in aliases)
               or (isinstance(child, ast.Attribute) and child.attr in _SPACE_PROPERTIES)
               for child in ast.walk(node))


def _alias_value(node: ast.AST, aliases: set[str]) -> bool:
    if isinstance(node, ast.Call):
        # Constructors that accept a shape do not themselves represent it.
        return ast.unparse(node.func) in {"len", "int", "wp.static"} and any(
            _alias_value(arg, aliases) for arg in node.args
        )
    if isinstance(node, ast.Attribute):
        return node.attr in _SPACE_PROPERTIES
    if isinstance(node, ast.Name):
        return node.id in aliases
    return any(_alias_value(child, aliases) for child in ast.iter_child_nodes(node))


def _dimension_aliases(nodes: list[ast.AST]) -> set[str]:
    assignments = [(target.id, node.value) for node in nodes
                   if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None
                   for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
                   if isinstance(target, ast.Name)]
    aliases = set(_SPACE_PROPERTIES)
    while True:
        more = {name for name, value in assignments if _alias_value(value, aliases)}
        if more <= aliases:
            return aliases
        aliases.update(more)


def _array_shape(node: ast.expr, aliases: set[str]) -> bool:
    while isinstance(node, ast.Subscript):
        if _reads_dimension(node.slice, aliases):
            return False
        node = node.value
    return isinstance(node, ast.Attribute) and node.attr == "shape"


def _dimension_dispatches(tree: ast.Module):
    nodes = list(ast.walk(tree))
    aliases = _dimension_aliases(nodes)
    shape_guards = {test for node in nodes
                    if isinstance(node, ast.If) and len(node.body) == 1 and isinstance(node.body[0], ast.Raise)
                    for test in ast.walk(node.test) if isinstance(test, ast.Compare)
                    if any(_array_shape(value, aliases) for value in (test.left, *test.comparators))}
    for node in nodes:
        if isinstance(node, ast.Compare):
            if node not in shape_guards and _reads_dimension(node, aliases):
                yield node
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            if _reads_dimension(node.iter, aliases):
                yield node
        elif isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
            # Comparisons are checked separately, including inside wp.static.
            if not any(isinstance(child, ast.Compare) for child in ast.walk(node.test)):
                if _reads_dimension(node.test, aliases):
                    yield node
        elif isinstance(node, ast.Match) and _reads_dimension(node.subject, aliases):
            yield node
        elif isinstance(node, ast.Subscript) and _reads_dimension(node.slice, aliases):
            yield node


def _violations(path: Path, tree: ast.Module):
    generic = not _provider_module(_module_name(path))
    package = _package(path)
    for module, name, node in _imports(path, tree):
        if module is None:
            yield "dynamic-import", ast.unparse(node)
        elif generic:
            imported = module if name is None else f"{module}.{name}"
            if _provider_module(imported):
                yield "provider-import", imported
            if package in _GENERIC_PACKAGES and any(
                imported == space or imported.startswith(space + ".") for space in _SPACE_IMPORTS
            ):
                yield "concrete-space-import", imported
    if generic and package not in {"geometry", "kd", "octree"}:
        for node in _dimension_dispatches(tree):
            yield "dimension-dispatch", ast.unparse(node)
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
                    and any(isinstance(side, ast.Attribute) and side.attr in ("name", "__name__")
                            for side in pair)
                    and any(map(_string_operand, pair))):
                yield "name-dispatch", ast.unparse(node)
            if (isinstance(op, (ast.Is, ast.IsNot)) and not any(map(_is_none, pair))
                    and any(map(_refers_to_provider, pair))):
                yield "identity-check", f"{ast.unparse(left)} {'is' if isinstance(op, ast.Is) else 'is not'} {ast.unparse(right)}"


def current_violations() -> Counter[tuple[str, str, str]]:
    return Counter((str(path.relative_to(SOURCE.parents[1])), rule, detail)
                   for path, tree in _sources(SOURCE) for rule, detail in _violations(path, tree))


def package_edges() -> set[tuple[str, str]]:
    return _package_edges(_sources(SOURCE))


def _package_edges(sources) -> set[tuple[str, str]]:
    edges = set()
    for path, tree in sources:
        source = _package(path)
        for module, name, _ in _imports(path, tree):
            if module is None:
                continue
            parts = module.split(".")
            if parts[0] != "sengi":
                continue
            # "from sengi import bvh" names the package through the imported name.
            target = parts[1] if len(parts) > 1 else name
            if source and target and target != source and (SOURCE / target).is_dir():
                edges.add((source, target))
    return edges


_CPP_TOKENS = re.compile(
    r'(?P<comment>//[^\n]*|/\*.*?\*/)'
    r'|(?P<raw_string>R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)")'
    r'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
    re.DOTALL,
)
_INCLUDE = re.compile(r'^[^\S\n]*#[^\S\n]*include[^\S\n]*(?:"([^"\n]+)"|<([^>\n]+)>)', re.MULTILINE)


def _included_headers(path: Path, text: str, include_dirs: tuple[Path, ...]):
    # C++ splices physical lines before replacing comments with whitespace.
    text = re.sub(r"\\\r?\n", "", text)
    text = _CPP_TOKENS.sub(
        lambda token: " " if token["comment"] else '""' if token["raw_string"] else token[0],
        text,
    )
    for quoted, angled in _INCLUDE.findall(text):
        name = quoted or angled
        local = (path.parent / name).resolve()
        if quoted and local.is_relative_to(SOURCE) and local.is_file():
            yield local
            continue
        # Cross-package includes can also be relative to the source or a
        # native include directory. External headers have no package edge.
        for directory in include_dirs:
            target = (directory / name).resolve()
            if target.is_relative_to(SOURCE) and target.is_file():
                yield target


def _native_dependencies():
    native_dirs = tuple(path for path in SOURCE.rglob("native") if path.is_dir())
    include_dirs = (SOURCE, *native_dirs)
    for directory in native_dirs:
        for path in directory.rglob("*"):
            if path.suffix not in {".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl"} or not path.is_file():
                continue
            for target in _included_headers(path, path.read_text(), include_dirs):
                yield path, target


def _native_provider_include(source: Path, target: Path) -> bool:
    return _package(source) != PROVIDER_PACKAGE and _package(target) == PROVIDER_PACKAGE


def _native_package_edges(dependencies) -> set[tuple[str, str]]:
    return {(a, b) for source, target in dependencies
            if (a := _package(source)) and (b := _package(target)) and a != b}


def cycle_edges(edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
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


def test_packages_use_public_interfaces():
    """There is no baseline for private access across packages."""
    repo = SOURCE.parents[1]
    sources = (*_sources(SOURCE), *_sources(repo / "tests"), *_sources(repo / "benchmarks"))
    violations = [(str(path.relative_to(repo)), *entry)
                  for path, tree in sources for entry in _private_access(path, tree)]
    assert not violations, "cross-package access requires a public interface:\n" + _format(violations)


def test_private_access_detects_imports_attributes_and_keywords():
    path = SOURCE / "queries" / "example.pyi"
    tree = ast.parse(
        "from ..bvh.tree import _pack_nodes as pack\n"
        "import sengi.bvh._internal as internal\n"
        "import sengi.bvh.device_tree\n"
        "import sengi.warp.launch\n"
        "from sengi.bvh.device_tree import TreeData as Tree\n"
        "from sengi.warp import launch\n"
        "from sengi.warp.launch import bind_query as bind\n"
        "sengi.bvh.device_tree._helper()\n"
        "lambda: launch._helper()\n"
        "def query(tree: 'Tree'):\n"
        "    alias = tree\n"
        "    alias._schema\n"
        "    Tree()._schema\n"
        "    tree.validate_geometry(_geometry=None)\n"
        "    bind(_check_batch=None)\n"
        "    launch.bind_query(_check_batch=None)\n"
    )
    assert [violation for _, *violation in _private_access(path, tree)] == [
        ["private-import", "sengi.bvh.tree._pack_nodes"],
        ["private-import", "sengi.bvh._internal"],
        ["private-attribute", "sengi.bvh.device_tree._helper"],
        ["private-attribute", "launch._helper"],
        ["private-attribute", "alias._schema"],
        ["private-attribute", "Tree()._schema"],
        ["private-keyword", "tree.validate_geometry(_geometry=...)"],
        ["private-keyword", "bind(_check_batch=...)"],
        ["private-keyword", "launch.bind_query(_check_batch=...)"],
    ]


def test_private_access_allows_dunders_and_named_tuple_api():
    path = SOURCE / "queries" / "example.py"
    tree = ast.parse(
        "from sengi.bvh import __all__, tree\n"
        "from sengi.bvh.tree import BVHPayload as Payload\n"
        "from sengi.bvh.device_tree import TreeData\n"
        "tree.__file__\n"
        "Payload.__name__\n"
        "Payload._fields\n"
        "Payload._field_defaults\n"
        "Payload._make(values)\n"
        "def query(payload: Payload, data: TreeData):\n"
        "    payload._replace(root=0)\n"
        "    payload._asdict()\n"
        "    payload._private\n"
        "    data._replace()\n"
    )
    assert [violation for _, *violation in _private_access(path, tree)] == [
        ["private-attribute", "payload._private"],
        ["private-attribute", "data._replace"],
    ]


def test_private_access_respects_boundaries_and_shadowing():
    path = SOURCE / "bvh" / "example.py"
    tree = ast.parse(
        "from .tree import _pack_nodes\n"
        "from ..kd import _internal\n"
        "from ..octree import _internal\n"
        "from sengi.bvh import tree\n"
        "from sengi.warp import launch\n"
        "from outside import _local\n"
        "pack = tree._pack_nodes\n"
        "pack(_option=True)\n"
        "launch.bind_query(check_batch=None)\n"
        "def local(launch):\n"
        "    launch._helper(_option=True)\n"
        "def reassigned():\n"
        "    launch = _local()\n"
        "    launch._helper(_option=True)\n"
        "[launch._helper() for launch in items]\n"
    )
    assert not list(_private_access(path, tree))
    comprehension = ast.parse(
        "from sengi.warp import launch\n"
        "[launch for launch in launch._header_fingerprint(())]\n"
    )
    assert list(_private_access(path, comprehension)) == [
        (2, "private-attribute", "launch._header_fingerprint"),
    ]
    for package in ("kd", "octree"):
        assert not list(_private_access(SOURCE / package / "example.py", ast.parse(
            "from sengi.bvh.tree import _pack_nodes\n"
        )))
    external = ast.parse("from sengi.bvh.tree import _pack_nodes")
    for directory in ("tests", "benchmarks"):
        external_path = SOURCE.parents[1] / directory / "example.py"
        assert list(_private_access(external_path, external)) == [
            (1, "private-import", "sengi.bvh.tree._pack_nodes"),
        ]


def test_package_import_graph_is_acyclic():
    """AGENTS.md: dependencies point from providers to generic code to contracts."""
    assert not CYCLE_EDGE_BASELINE
    cycles = cycle_edges(package_edges() | _native_package_edges(_native_dependencies()))
    assert not cycles, ("cross-package dependencies that close a package cycle; depend on a "
                        "lower layer or move the shared type down:\n" + _format(cycles))


def test_native_header_dependencies_follow_package_rules():
    dependencies = tuple(_native_dependencies())
    forbidden = [(source.relative_to(SOURCE), target.relative_to(SOURCE))
                 for source, target in dependencies if _native_provider_include(source, target)]
    assert not forbidden, "generic headers include primitive headers:\n" + _format(forbidden)
    cycles = cycle_edges(_native_package_edges(dependencies))
    assert not cycles, "native includes close a package cycle:\n" + _format(cycles)


def test_util_is_the_lowest_package():
    outgoing = []
    for path, tree in _sources(SOURCE / "util"):
        for module, name, _ in _imports(path, tree):
            if module is None:
                continue
            imported = f"{module}.{name}" if name else module
            if (imported == "sengi" or imported.startswith("sengi.")) and not (
                imported == "sengi.util" or imported.startswith("sengi.util.")
            ):
                outgoing.append((path.relative_to(SOURCE), imported))
    for source, target in _native_dependencies():
        if _package(source) == "util" and _package(target) != "util":
            outgoing.append((source.relative_to(SOURCE), target.relative_to(SOURCE)))
    assert not outgoing, "util depends on another Sengi package:\n" + _format(outgoing)


def test_rules_detect_known_patterns():
    """Guard the checker itself against silently matching nothing."""
    path = SOURCE / "queries" / "example.py"
    tree = ast.parse(
        "from sengi.primitives.triangles import Triangles3\n"
        "from sengi.primitives import Points3\n"
        "from ..primitives.arbitrary_provider import ArbitraryItem\n"
        "from sengi.warp.contracts import PrimitiveSpec\n"
        "from sengi.geometry.boxes import boxes_overlap\n"
        "flag = getattr(primitive, 'traversal_hints', False)\n"
        "if primitive.name == 'triangles': pass\n"
        "if type(primitive).__name__ in ('Triangles',): pass\n"
        "description = type(primitive).__name__\n"
        "fast = ops.intersect is getattr(primitive, 'intersect', None)\n"
        "ok = primitive.intersect is None\n"
        "values = [getattr(tree, field) for field in fields]\n"
    )
    found = Counter(rule for rule, _ in _violations(path, tree))
    assert found == Counter({"provider-import": 3, "attribute-probe": 2,
                             "name-dispatch": 2, "identity-check": 1})
    provider = SOURCE / PROVIDER_PACKAGE / "example.py"
    assert [rule for rule, _ in _violations(provider, tree)] == ["identity-check"]


def test_dimension_dispatch_distinguishes_shape_validation():
    path = SOURCE / "queries" / "example.py"
    rejected = (
        "if wp.static(primitive.space.dimension == 3): pass",
        "for axis in range(axes): pass",
        "is_planar = axes == 2",
        "if point_shape == (2,): pass",
        "for axis in range(pair_shape[1]): pass",
        "if wp.static(pair_shape): pass",
        "match pair_shape[1]:\n    case 3: pass",
        "lookup[pair_shape]",
        "if values.shape[-1:] != (axes,): use_alternate_path()",
        "if values.shape[axes] == 2: raise ValueError()",
        "if axes == 2 and values.shape: raise ValueError()",
    )
    setup = ("axes = primitive.space.dimension\n"
             "point_shape = primitive.space.point_shape\n"
             "pair_shape = primitive.space.point_pair_shape\n")
    for statement in rejected:
        tree = ast.parse(setup + statement)
        assert {rule for rule, _ in _violations(path, tree)} == {"dimension-dispatch"}, statement
        assert not list(_violations(SOURCE / "geometry" / "example.py", tree))
    accepted = (
        "if values.shape[-1:] != (axes,): raise ValueError()\n"
        "if values.shape[-2:] != pair_shape: raise ValueError()\n"
        "allocate(point_shape)\n"
    )
    assert not list(_violations(path, ast.parse(setup + accepted)))


def test_generic_packages_cannot_import_concrete_spaces():
    tree = ast.parse(
        "import sengi.geometry.space as spaces\n"
        "from sengi.geometry.space import Space2\n"
        "from sengi.geometry import Space3, space\n"
        "from ..geometry.space import Space3\n"
        "from sengi.warp.contracts import SpaceSpec\n"
    )
    for package in _GENERIC_PACKAGES:
        assert Counter(rule for rule, _ in _violations(SOURCE / package / "example.pyi", tree)) == {
            "concrete-space-import": 5,
        }
    assert not list(_violations(SOURCE / "primitives" / "example.py", tree))


def test_package_edges_include_stubs_local_and_dynamic_imports(tmp_path, monkeypatch):
    root = tmp_path / "src" / "sengi"
    files = {
        "geometry/__init__.pyi": "from . import space\nfrom .. import warp\n",
        "geometry/space.py": "",
        "warp/__init__.py": "",
        "queries/example.py": (
            "import importlib\n"
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from sengi import bvh\n"
            "def load():\n"
            "    from sengi.metrics import metric\n"
            "    importlib.import_module('sengi.geometry.space')\n"
            "    importlib.import_module('..sample', package='sengi.jax.internal')\n"
            "    __import__('sengi.boundary.example')\n"
        ),
        "queries/extension.pyi": "from sengi.primitives import points\n",
        "boundary/example.py": "",
        "bvh/__init__.py": "",
        "metrics/__init__.py": "",
        "jax/sample.py": "",
        "primitives/points.py": "",
        "warp/native/abi.h": '#include "geometry/native/vectors.h"\n',
        "geometry/native/vectors.h": "",
    }
    for relative, contents in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    monkeypatch.setitem(globals(), "SOURCE", root)

    edges = package_edges()
    assert edges == {
        ("geometry", "warp"),
        ("queries", "bvh"), ("queries", "metrics"), ("queries", "geometry"),
        ("queries", "jax"), ("queries", "boundary"), ("queries", "primitives"),
    }
    assert current_violations() == {
        ("src/sengi/queries/extension.pyi", "provider-import", "sengi.primitives.points"): 1,
        ("src/sengi/queries/example.py", "concrete-space-import", "sengi.geometry.space"): 1,
    }
    dependencies = _native_package_edges(_native_dependencies())
    assert cycle_edges(edges | dependencies) == {("geometry", "warp"), ("warp", "geometry")}


def test_dynamic_imports_detect_unresolved_targets_and_provider_imports():
    path = SOURCE / "queries" / "__init__.py"
    tree = ast.parse(
        "from importlib import import_module as load\n"
        'load(f"{__name__}.{name}")\n'
        'load(f"sengi.bvh.{name}")\n'
        "__import__(name)\n"
        "load('..primitives.points', 'sengi.queries')\n"
    )
    assert Counter(rule for rule, _ in _violations(path, tree)) == {
        "dynamic-import": 2,
        "provider-import": 1,
    }


def test_native_rules_detect_primitive_includes_and_package_cycles():
    source = SOURCE / "geometry/native/example.h"
    primitive = SOURCE / "primitives/triangles/native/triangle_distance.h"
    targets = list(_included_headers(
        source, '#include "builtin.h"\n# include "../../primitives/triangles/native/triangle_distance.h"\n',
        (SOURCE,),
    ))
    assert targets == [primitive]
    assert _native_provider_include(source, primitive)
    assert not _native_provider_include(primitive, source)
    edges = _native_package_edges([(source, primitive), (primitive, source)])
    assert edges == {("geometry", "primitives"), ("primitives", "geometry")}
    assert cycle_edges(edges) == edges


def test_native_include_directives_respect_comments_and_continuations():
    source = SOURCE / "geometry/native/example.h"
    primitive = SOURCE / "primitives/triangles/native/triangle_distance.h"
    directories = (SOURCE, primitive.parent)
    commented_out = (
        '// #include "triangle_distance.h"\n'
        '/*\n#include "triangle_distance.h"\n*/\n'
        '// continued comment \\\n#include "triangle_distance.h"\n'
        'auto example = R"cpp(\n#include "triangle_distance.h"\n)cpp";\n'
    )
    assert list(_included_headers(source, commented_out, directories)) == []

    inline_comment = (
        'auto example = "escaped quote \\" /*";\n'
        '#inc\\\nlude /* owner\n*/ "../../primitives/triangles/native/triangle_distance.h"\n'
    )
    assert list(_included_headers(source, inline_comment, directories)) == [primitive]

    for directive in ('#include "triangle_distance.h"', '#include <triangle_distance.h>'):
        assert list(_included_headers(source, directive, directories)) == [primitive]
