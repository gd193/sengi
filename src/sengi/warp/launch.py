"""Binding and launch infrastructure for factory-built Warp queries."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
from hashlib import sha256
from pathlib import Path
from threading import RLock
import linecache
from itertools import count
from typing import Any, Callable

import warp as wp
from warp.types import is_array, types_equal

from sengi.util.precision import Arithmetic, FP32
from sengi.jax.ffi import QueryOrder, batched_kernel
from sengi.warp.contracts import DevicePrimitiveSpec, struct_fields
from sengi.util.headers import NativeHeaderProvider, query_build_options
from sengi.warp.arrays import array_reader, store_array, validate_device_array


_names = count()


def _query_module_options(build: wp.ModuleBuildOptions) -> dict[str, Any]:
    # approved by Eric Volkmann, 2026-12-05
    return {"extra_build_options": build, "fast_math": True}


@dataclass(frozen=True)
class TraversalABI:
    """Warp tree schema and native options supplied by the traversal engine."""

    tree_type: Any
    _build_options: wp.ModuleBuildOptions = field(repr=False)

    @property
    def build_options(self) -> wp.ModuleBuildOptions:
        """Return a copy of the ABI's native build options."""
        return self._build_options.merged()


@dataclass(frozen=True)
class BoundQuery:
    """A specialized device call and its native build requirements."""

    primitive: object
    block_dim: int
    device: Any = field(kw_only=True)
    build_options: wp.ModuleBuildOptions = field(kw_only=True, repr=False)
    components: tuple[tuple[str, str], ...] = field(default=(), kw_only=True)

    @property
    def module_options(self) -> dict[str, Any]:
        """Warp module options shared by array and caller-owned kernels."""
        return _query_module_options(self.build_options)

    def describe(self) -> dict[str, object]:
        """Describe the selected host-side composition without compiling it."""
        return {
            "query": type(self).__name__,
            "primitive": type(self.primitive).__name__,
            "block_dim": self.block_dim,
            "components": dict(self.components),
        }


@dataclass(frozen=True)
class ArrayQuery(BoundQuery):
    """A bound query with a flat Warp kernel for the JAX array ABI.

    `kernel_arguments` records the ordered names and types of the flat ABI.
    `check_batch` validates the flattened query count, including under vmap.
    """

    kernel: wp.Kernel
    num_query_args: int
    num_outputs: int
    kernel_arguments: tuple[tuple[str, Any], ...] = field(kw_only=True, repr=False)
    tree_type: Any = field(kw_only=True, repr=False)
    check_batch: Callable[[int], None] | None = field(default=None, kw_only=True)
    group_types: tuple = field(default=(), kw_only=True)

    def launch(self, tree, geometry, shape, *args, output_shapes=None, metadata=(),
               order: QueryOrder | None = None):
        """Flatten query and tree payloads for the bound JAX kernel."""
        tree.validate_geometry(geometry, self.primitive)
        tree.validate_array_layout()
        if len(metadata) != len(self.group_types):
            raise ValueError("query metadata does not match its static schema")
        for arg, (name, _) in zip(args, self.kernel_arguments[:self.num_query_args], strict=True):
            if is_array(arg):
                validate_device_array(arg, name)
        output_names = tuple(name for name, _ in self.kernel_arguments[-self.num_outputs:])
        call = batched_kernel(self.kernel, self.num_query_args, output_names, self.block_dim,
                              output_shapes, self.check_batch)
        extra = tuple(a for value, schema in zip(metadata, self.group_types, strict=True)
                      for a in struct_arrays(value, schema))
        if order is not None:
            if not isinstance(order, QueryOrder):
                raise TypeError("order must be a QueryOrder from morton_order")
            args = order.gather(shape, args)
        values = call(*args, *struct_arrays(tree, self.tree_type),
                      *struct_arrays(geometry, self.primitive.data_type), *extra)
        if order is not None:
            values = order.restore(values)
        return tuple(v.reshape(shape+v.shape[1:]) for v in values)


def array_kernel(name, arguments, body, bindings, *, build):
    """Materialize only the flat FFI signature; algorithms stay Warp functions."""
    declarations = ", ".join(f"{key}: T{i}" for i, (key, _) in enumerate(arguments))
    source = f"def {name}({declarations}):\n" + "\n".join("    " + line for line in body) + "\n"
    filename = f"<warp_bvh_{name}_{next(_names)}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"__name__": __name__, "wp": wp, "store_array": store_array, **bindings}
    namespace.update({f"T{i}": value for i, (_, value) in enumerate(arguments)})
    exec(compile(source, filename, "exec"), namespace)
    return wp.kernel(module="unique", enable_backward=False,
                     module_options=_query_module_options(build))(namespace[name])


def struct_arguments(prefix, struct_type):
    fields = struct_fields(struct_type)
    if any(not is_array(dtype) or not types_equal(wp.array(dtype=dtype.dtype, ndim=dtype.ndim), dtype)
           for dtype in fields.values()):
        raise TypeError("payload struct fields must be Warp arrays")
    return [(f"{prefix}_{name}", dtype) for name, dtype in fields.items()]


def struct_body(prefix, struct_type, symbol):
    return [f"{prefix} = {symbol}()", *(
        f"{prefix}.{name} = {prefix}_{name}" for name in struct_fields(struct_type))]


def struct_arrays(value, struct_type):
    fields = struct_fields(struct_type)
    arrays = tuple(getattr(value, name) for name in fields)
    for name, array in zip(fields, arrays, strict=True):
        if is_array(array):
            validate_device_array(array, name)
    return arrays


def bind_query(query_type, name, primitive: DevicePrimitiveSpec[Any, Any, Any],
               inputs, outputs, body, bindings, block_dim, *,
               device, abi: TraversalABI, groups=(), native_providers: tuple[NativeHeaderProvider, ...] = (),
               arithmetic: Arithmetic = FP32, components=(),
               native_requirements=(), check_batch: Callable[[int], None] | None = None,
               **options):
    """Bind an array kernel using the supplied traversal ABI."""
    schemas = (("tree", abi.tree_type), ("geometry", primitive.data_type), *groups)
    arguments = (*inputs, *(arg for prefix, schema in schemas for arg in struct_arguments(prefix, schema)), *outputs)
    body = [*(line for prefix, schema in schemas for line in struct_body(prefix, schema, prefix+"_type")), *body]
    bindings = {
        **{prefix+"_type": schema for prefix, schema in schemas},
        **{f"read_{name}": array_reader(dtype.dtype) for name, dtype in inputs},
        **bindings,
    }
    build = query_build_options(primitive, primitive.space, *native_providers, arithmetic, base=abi.build_options,
                                requirements=native_requirements)
    kernel = array_kernel(name, arguments, ["i = wp.tid()", *body], bindings,
                          build=build)
    return query_type(primitive, block_dim, kernel, len(inputs), len(outputs),
                      kernel_arguments=arguments, device=device, build_options=build, tree_type=abi.tree_type,
                      group_types=tuple(schema for _, schema in groups), check_batch=check_batch,
                      components=(*components, ("arithmetic", arithmetic.name)), **options)


def bind_device_query(query_type, primitive: DevicePrimitiveSpec[Any, Any, Any], block_dim, *,
                      device, abi: TraversalABI, native_providers: tuple[NativeHeaderProvider, ...] = (),
                      arithmetic: Arithmetic = FP32, components=(), native_requirements=(), **options):
    """Bind a device call and register its build requirements on the query."""
    build = query_build_options(primitive, primitive.space, *native_providers, arithmetic, base=abi.build_options,
                                requirements=native_requirements)
    return query_type(primitive, block_dim, device=device, build_options=build,
                      components=(*components, ("arithmetic", arithmetic.name)), **options)


def cache_query(factory):
    """Reuse a specialization while the contents of its native headers match."""
    cache = {}
    lock = RLock()

    @wraps(factory)
    def bind(*args, **kwargs):
        key = (args, tuple(kwargs.items()))
        with lock:
            previous = cache.get(key)
            if previous is not None:
                query, dependencies, fingerprint = previous
                if _header_fingerprint(dependencies) == fingerprint:
                    return query
            query = factory(*args, **kwargs)
            dependencies = tuple(Path(path) for path in query.build_options.extra_build_dependencies)
            cache[key] = query, dependencies, _header_fingerprint(dependencies)
            return query

    return bind


def _header_fingerprint(dependencies):
    return tuple(sha256(path.read_bytes()).digest() for path in dependencies)
