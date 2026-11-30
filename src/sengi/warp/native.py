"""Declarations for headers used by native Warp callbacks."""
from collections.abc import Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

import warp as wp


@dataclass(frozen=True)
class NativeHeaders:
    """CPU and CUDA headers owned by a primitive or static query policy.

    Header names are relative to the absolute include directories. Declare
    transitive package-local files in dependencies so Warp hashes their contents.
    """
    include_dirs: tuple[Path, ...]
    headers: tuple[str, ...]
    dependencies: tuple[Path, ...] = ()
    _entries: tuple[Path, ...] = field(init=False, repr=False)
    _additional: tuple["NativeHeaders", ...] = field(default=(), kw_only=True, repr=False)

    def __post_init__(self):
        directories = tuple(Path(path) for path in self.include_dirs)
        headers = tuple(self.headers)
        dependencies = tuple(Path(path) for path in self.dependencies)
        for directory in directories:
            if not directory.is_absolute() or not directory.is_dir():
                raise ValueError(f"native include directory must be absolute and exist: {directory}")
        for header in headers:
            if not header or Path(header).is_absolute() or ".." in Path(header).parts:
                raise ValueError(f"native entry header must be relative to an include directory: {header!r}")
        for dependency in dependencies:
            if not dependency.is_absolute() or not dependency.is_file():
                raise ValueError(f"native dependency must be an absolute existing file: {dependency}")
        object.__setattr__(self, "include_dirs", directories)
        object.__setattr__(self, "headers", headers)
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "_entries", self._entry_paths())

    def _entry_paths(self) -> tuple[Path, ...]:
        entries = []
        for name in self.headers:
            header = next((path for directory in self.include_dirs
                           if (path := directory / name).is_file()), None)
            if header is None:
                raise ValueError(f"native entry header was not found: {name}")
            if any(character in str(header) for character in '\"\n\r'):
                raise ValueError(f"native entry header cannot be quoted in C++: {header!s}")
            entries.append(header)
        return tuple(entries)

    def to_build_options(self) -> wp.ModuleBuildOptions:
        """Convert these headers to Warp include and dependency options."""
        own = native_options(self.include_dirs,
                             "".join(f'#include "{header.as_posix()}"\n' for header in self._entries),
                             (*self._entries, *self.dependencies))
        return merge_native_options(own, *(other.to_build_options() for other in self._additional))

    def merged(self, *others: "NativeHeaders | None") -> "NativeHeaders":
        """Combine declarations while retaining each header's include resolution."""
        merged = merge_native_headers(self, *others)
        assert merged is not None
        return merged

    def _declarations(self) -> tuple["NativeHeaders", ...]:
        if not self._additional:
            return (self,)
        return (replace(self, _additional=()), *self._additional)


def merge_native_headers(*declarations: NativeHeaders | None) -> NativeHeaders | None:
    """Combine optional declarations in first-use order."""
    unique = {}
    for declaration in declarations:
        if declaration is None:
            continue
        if not isinstance(declaration, NativeHeaders):
            raise TypeError("native must be a NativeHeaders declaration")
        for headers in declaration._declarations():
            unique[headers] = None
    if not unique:
        return None
    first, *additional = unique
    return replace(first, _additional=tuple(additional)) if additional else first


@runtime_checkable
class NativeHeaderProvider(Protocol):
    """An object that declares its native header requirements."""

    @property
    def native(self) -> NativeHeaders | None: ...


def native_record_providers(record: object) -> Iterator[NativeHeaderProvider]:
    """Collect providers once, in first-use order through records and tuples."""
    visited: dict[int, object] = {}

    def visit(value: object) -> Iterator[NativeHeaderProvider]:
        if isinstance(value, (type, NativeHeaders)) or id(value) in visited:
            return
        visited[id(value)] = value
        if isinstance(value, NativeHeaderProvider):
            yield value
        if is_dataclass(value):
            for member in fields(value):
                yield from visit(getattr(value, member.name))
        if isinstance(value, tuple):
            for child in value:
                yield from visit(child)

    try:
        yield from visit(record)
    finally:
        visited.clear()


def native_options(include_dirs=(), preamble="", dependencies=()):
    return wp.ModuleBuildOptions(
        extra_cpu_include_dirs=include_dirs, extra_cuda_include_dirs=include_dirs,
        extra_cpu_preamble=preamble, extra_cuda_preamble=preamble,
        extra_build_dependencies=dependencies,
    )


_PACKAGE = Path(__file__).resolve().parents[1]


def package_headers(owner, *headers, dependencies=(), include_owners=()):
    directories = tuple(_PACKAGE / name / "native" for name in (owner, *include_owners))
    return NativeHeaders(directories, headers, tuple(_PACKAGE / path for path in dependencies))


def _missing_lines(existing, addition):
    seen = set(existing.splitlines())
    return "\n".join(line for line in addition.splitlines() if line and line not in seen)


def merge_native_options(build, *requirements):
    """Add Sengi's generated include and ABI lines once, in dependency order."""
    for required in requirements:
        build = build.merged(wp.ModuleBuildOptions(
            extra_cpu_include_dirs=required.extra_cpu_include_dirs,
            extra_cuda_include_dirs=required.extra_cuda_include_dirs,
            extra_cpu_preamble=_missing_lines(build.extra_cpu_preamble, required.extra_cpu_preamble),
            extra_cuda_preamble=_missing_lines(build.extra_cuda_preamble, required.extra_cuda_preamble),
            extra_build_dependencies=required.extra_build_dependencies,
        ))
    return build


def resolve_native_headers(provider: NativeHeaderProvider) -> NativeHeaders | None:
    """Read and validate a provider's required native attribute."""
    if not isinstance(provider, NativeHeaderProvider):
        raise TypeError(f"{type(provider).__name__} must declare a native attribute")
    declaration = provider.native
    if declaration is not None and not isinstance(declaration, NativeHeaders):
        raise TypeError("native must be a NativeHeaders declaration")
    return declaration


def query_build_options(*providers: NativeHeaderProvider, base: wp.ModuleBuildOptions,
                        requirements: tuple[wp.ModuleBuildOptions, ...] = ()) -> wp.ModuleBuildOptions:
    """Combine the caller's native base, provider headers and additional requirements."""
    build = base
    for provider in providers:
        declaration = resolve_native_headers(provider)
        if declaration is not None:
            build = merge_native_options(build, declaration.to_build_options())
    return merge_native_options(build, *requirements)
