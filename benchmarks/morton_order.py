"""Morton order for resident triangle query batches supplied to Warp kernels."""

from dataclasses import dataclass, replace
from functools import cache

import jax
import numpy as np
import warp as wp

from sengi.geometry.space import Space3
from sengi.warp.launch import array_kernel
from sengi.warp.sort import morton_order, morton_order_device


@wp.kernel
def _centers(
    lower: wp.array[wp.vec3], upper: wp.array[wp.vec3], points: wp.array[wp.vec3]
):
    i = wp.tid()
    points[i] = 0.5 * (lower[i] + upper[i])


@cache
def _gather_kernel(width):
    @wp.kernel(module="unique", enable_backward=False)
    def gather_rows(
        source: wp.array[wp.uint32],
        target: wp.array[wp.uint32],
        order: wp.array[int],
    ):
        i = wp.tid()
        j = order[i]
        for k in range(wp.static(width)):
            target[i * wp.static(width) + k] = source[j * wp.static(width) + k]

    return gather_rows


@cache
def _restore_kernels(widths):
    """Scatter compact multi-field rows into one aligned 32-byte sector each."""
    order = [("order", wp.array(dtype=int))]
    fields = [(f"f{k}", wp.array(dtype=wp.uint32)) for k in range(len(widths))]
    scatter = ["i = wp.tid()", "j = order[i]"]
    build = wp.ModuleBuildOptions()
    if len(widths) == 1 or sum(widths) > 8:
        # A single field is already contiguous. Keep wide lists bounded without
        # staging another batch of potentially large hit or neighbor arrays.
        targets = [(f"dst{k}", dtype) for k, (_, dtype) in enumerate(fields)]
        for k, width in enumerate(widths):
            scatter.extend(
                [
                    f"for w in range({width}):",
                    f"    dst{k}[j * {width} + w] = f{k}[i * {width} + w]",
                ]
            )
        return array_kernel(
            "restore_rows", order + fields + targets, scatter, {}, build=build
        ), None

    packed = [("rows", wp.array(dtype=wp.vec4ui))]
    words = [
        f"f{k}[i * {width} + {w}]"
        for k, width in enumerate(widths)
        for w in range(width)
    ]
    unpack = ["i = wp.tid()"]
    for offset in range(0, len(words), 4):
        slot = offset // 4
        group = words[offset : offset + 4]
        values = ", ".join(group + ["wp.uint32(0)"] * (4 - len(group)))
        scatter.append(f"v{slot} = wp.vec4ui({values})")
        unpack.append(f"v{slot} = rows[i * 2 + {slot}]")
        unpack.extend(f"{word} = v{slot}[{k}]" for k, word in enumerate(group))
    # Finish loading the row before writing either half of its scattered sector.
    scatter.extend(
        f"rows[j * 2 + {slot}] = v{slot}" for slot in range((len(words) + 3) // 4)
    )
    return (
        array_kernel(
            "scatter_rows",
            order + fields + packed,
            scatter,
            {},
            build=build,
        ),
        array_kernel("unpack_rows", packed + fields, unpack, {}, build=build),
    )


def _constant_rows(array):
    """Check the immutable fixture before capture, preserving signed zeros and NaN bits."""
    words = np.ascontiguousarray(array).view(np.uint32).reshape(len(array), -1)
    return np.array_equal(words[0], words[-1]) and np.all(words == words[0])


def row_words(array):
    """Alias the complete row representation, including vector and struct fields."""
    size = array.size * wp.types.type_size_in_bytes(array.dtype)
    if size % (4 * array.shape[0]):
        raise ValueError(
            "Morton ordering requires whole 32-bit words in each query row"
        )
    return wp.array(
        ptr=array.ptr, dtype=wp.uint32, shape=(size // 4,), device=array.device
    )


@dataclass
class _Rows:
    original: object
    workspace: object
    source: object
    target: object
    width: int

    @classmethod
    def allocate(cls, array):
        workspace = wp.empty_like(array)
        source = row_words(array)
        return cls(
            array,
            workspace,
            source,
            row_words(workspace),
            source.size // array.shape[0],
        )


@dataclass
class _OrderedLaunch:
    query: object
    inputs: list
    results: list
    positions: object
    boxes: tuple
    space: Space3
    scatter: object
    unpack: object
    packed: object = None
    prepared: object = None

    @property
    def device(self):
        return self.query.device

    @property
    def block_dim(self):
        return self.query.block_dim

    @property
    def outputs(self):
        return [r.workspace for r in self.results]

    def anchors(self):
        if self.boxes:
            wp.launch(
                _centers,
                self.query.size,
                [*self.boxes, self.positions],
                device=self.device,
            )
        return self.positions

    def gather(self, ids):
        for field in self.inputs:
            wp.launch(
                _gather_kernel(field.width),
                self.query.size,
                [field.source, field.target, ids],
                device=self.device,
            )

    def restore(self, ids=None):
        if ids is None:
            ids = self.prepared
        sources = [field.source for field in self.results]
        targets = [field.target for field in self.results]
        if self.unpack is None:
            wp.launch(
                self.scatter,
                self.query.size,
                [ids, *sources, *targets],
                device=self.device,
            )
        else:
            wp.launch(
                self.scatter,
                self.query.size,
                [ids, *sources, self.packed],
                device=self.device,
            )
            wp.launch(
                self.unpack,
                self.query.size,
                [self.packed, *targets],
                device=self.device,
            )

    def __call__(self):
        if self.prepared is not None:
            self.query()
            return
        # Capture Warp operations directly on the query stream. JAX dispatch
        # has its own stream and cannot participate in this Warp capture.
        ids = morton_order_device(self.space, self.anchors())
        self.gather(ids)
        self.query()
        self.restore(ids)


def ordered_launch(query, input_rows, order):
    """Wrap one bound launch, preserving its original per-query output order."""
    anchor = next(iter(input_rows))
    if anchor not in ("points", "origins", "lower"):
        raise ValueError("Morton ordering requires points, ray origins or query boxes")
    inputs = []
    bindings = list(query.inputs)
    for i, rows in enumerate(input_rows.values()):
        if not _constant_rows(rows):
            field = _Rows.allocate(query.inputs[i])
            inputs.append(field)
            bindings[i] = field.workspace
    outputs = [_Rows.allocate(array) for array in query.outputs]
    boxes = tuple(query.inputs[:2]) if anchor == "lower" else ()
    positions = wp.empty_like(query.inputs[0]) if boxes else query.inputs[0]
    sorted_query = replace(query, inputs=bindings)
    scatter, unpack = _restore_kernels(tuple(field.width for field in outputs))
    launch = _OrderedLaunch(
        sorted_query, inputs, outputs, positions, boxes, Space3(), scatter, unpack
    )
    if unpack is not None:
        launch.packed = wp.empty(2 * query.size, dtype=wp.vec4ui, device=query.device)
    if order == "presorted":
        # The diagnostic excludes the permutation, gather and restoration.
        anchors = launch.anchors()
        wp.synchronize_stream(wp.get_stream(query.device))
        with jax.default_device(wp.device_to_jax(query.device)):
            plan = morton_order(launch.space, wp.to_jax(anchors))
            launch.prepared = wp.from_jax(plan.indices.block_until_ready())
        launch.gather(launch.prepared)
    return launch
