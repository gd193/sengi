"""Register native query and traversal dependencies on a caller-owned Warp kernel."""
from threading import RLock
from typing import Protocol
from weakref import WeakKeyDictionary

import warp as wp

from sengi.warp.native import merge_native_options


_registrations = WeakKeyDictionary()
_lock = RLock()


class BuildOptionsProvider(Protocol):
    """Declare native requirements for a callable used by a Warp kernel."""

    @property
    def build_options(self) -> wp.ModuleBuildOptions: ...


def configure_query_kernel(kernel: wp.Kernel, *items: BuildOptionsProvider) -> wp.Kernel:
    """Merge native build requirements before compiling a custom Warp kernel.

    Pass every bound query and traversal used by the module, including
    indirect calls. A new registration replaces the previous requirements.
    Existing include paths, dependencies, preambles and compiler flags survive.
    This configures the module on the host before compilation, launch or data transfer.
    """
    if not isinstance(kernel, wp.Kernel):
        raise TypeError("kernel must be a decorated Warp kernel")
    if not items:
        raise ValueError("provide at least one bound query or traversal")
    with _lock:
        module = kernel.module
        options = wp.get_module_options(module)
        own = options.get("extra_build_options")
        previous = _registrations.get(module)
        if previous is not None:
            original, registered = previous
            if own is registered:
                own = original
        requirements = wp.ModuleBuildOptions()
        for item in items:
            requirements = merge_native_options(requirements, item.build_options)
        build = requirements if own is None else own.merged(requirements)
        wp.set_module_options({"extra_build_options": build}, module=module)
        _registrations[module] = own, build
    return kernel
