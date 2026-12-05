"""Register native query and traversal dependencies on a caller-owned Warp kernel."""
from os import fspath
from threading import RLock
from typing import Protocol
from weakref import WeakKeyDictionary

import warp as wp

from sengi.util.headers import merge_native_options
from sengi.warp.launch import BoundQuery


_registrations = WeakKeyDictionary()
_lock = RLock()
_PREAMBLE_BEGIN = "// sengi.warp.device begin native query requirements\n"
_PREAMBLE_END = "// sengi.warp.device end native query requirements"


class BuildOptionsProvider(Protocol):
    """Declare native requirements for a callable used by a Warp kernel."""

    @property
    def build_options(self) -> wp.ModuleBuildOptions: ...


def _caller_paths(current, caller, required):
    contributed = set(map(fspath, required)) - set(map(fspath, caller))
    return [path for path in current if fspath(path) not in contributed]


def _marked_preamble(required: str, previous: str) -> str:
    if not required and not previous:
        return ""
    separator = "\n" if required and not required.endswith("\n") else ""
    return _PREAMBLE_BEGIN + required + separator + _PREAMBLE_END + "\n"


def _replace_preamble(current: str, caller: str, required: str, replacement: str) -> str:
    if required:
        before, begin, rest = current.partition(_PREAMBLE_BEGIN)
        _, end, after = rest.partition(_PREAMBLE_END)
        if begin and end:
            if replacement:
                # The marked replacement already supplies its trailing newline.
                return before + replacement + after.removeprefix("\n")
            after = after.removeprefix("\n")
            if not after and before == caller + "\n":
                return caller
            return before + after
    separator = "\n" if current and replacement and not current.endswith("\n") else ""
    return current + separator + replacement


def _caller_options(current, caller, required) -> wp.ModuleBuildOptions:
    return wp.ModuleBuildOptions(
        extra_cpu_include_dirs=_caller_paths(current.extra_cpu_include_dirs,
                                             caller.extra_cpu_include_dirs, required.extra_cpu_include_dirs),
        extra_cuda_include_dirs=_caller_paths(current.extra_cuda_include_dirs,
                                              caller.extra_cuda_include_dirs, required.extra_cuda_include_dirs),
        extra_cpu_preamble=_replace_preamble(current.extra_cpu_preamble,
                                             caller.extra_cpu_preamble, required.extra_cpu_preamble, ""),
        extra_cuda_preamble=_replace_preamble(current.extra_cuda_preamble,
                                              caller.extra_cuda_preamble, required.extra_cuda_preamble, ""),
        extra_build_dependencies=_caller_paths(current.extra_build_dependencies,
                                               caller.extra_build_dependencies, required.extra_build_dependencies),
    )


def configure_query_kernel(kernel: wp.Kernel, *items: BuildOptionsProvider) -> wp.Kernel:
    """Apply native and compiler requirements before compiling a custom Warp kernel.

    Pass every bound query and traversal used by the module, including
    indirect calls. A new registration replaces the previous requirements.
    Bound queries require CUDA fast math. A registration with traversals
    alone restores the caller's fast-math setting. Other compiler flags,
    include paths, dependencies and preambles are preserved.
    This configures the module on the host before compilation, launch or data transfer.
    """
    if not isinstance(kernel, wp.Kernel):
        raise TypeError("kernel must be a decorated Warp kernel")
    if not items:
        raise ValueError("provide at least one bound query or traversal")
    with _lock:
        module = kernel.module
        options = wp.get_module_options(module)
        current = options.get("extra_build_options") or wp.ModuleBuildOptions()
        caller, registered, caller_fast_math = _registrations.get(
            module, (current, wp.ModuleBuildOptions(), None))
        own = _caller_options(current, caller, registered)
        requirements = merge_native_options(wp.ModuleBuildOptions(), *(item.build_options for item in items))
        requirements.extra_cpu_preamble = _marked_preamble(
            requirements.extra_cpu_preamble, registered.extra_cpu_preamble)
        requirements.extra_cuda_preamble = _marked_preamble(
            requirements.extra_cuda_preamble, registered.extra_cuda_preamble)
        build = own.merged(requirements)
        build.extra_cpu_preamble = _replace_preamble(
            current.extra_cpu_preamble, caller.extra_cpu_preamble, registered.extra_cpu_preamble,
            requirements.extra_cpu_preamble)
        build.extra_cuda_preamble = _replace_preamble(
            current.extra_cuda_preamble, caller.extra_cuda_preamble, registered.extra_cuda_preamble,
            requirements.extra_cuda_preamble)
        query = next((item for item in items if isinstance(item, BoundQuery)), None)
        module_options: dict[str, object] = {"extra_build_options": build}
        if query is not None:
            if caller_fast_math is None or not options["fast_math"]:
                caller_fast_math = options["fast_math"]
            module_options = query.module_options | module_options
        elif caller_fast_math is not None:
            module_options["fast_math"] = caller_fast_math and options["fast_math"]
            caller_fast_math = None
        wp.set_module_options(module_options, module=module)
        _registrations[module] = own.merged(), requirements.merged(), caller_fast_math
    return kernel
