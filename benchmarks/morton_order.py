"""Morton order for resident triangle query batches supplied to Warp kernels."""

from dataclasses import dataclass, replace

import jax
import warp as wp

from sengi.geometry.space import Space3
from sengi.warp.sort import morton_keys_device, morton_order, sort_permutation_device


@wp.kernel
def _centers(
    lower: wp.array[wp.vec3], upper: wp.array[wp.vec3], points: wp.array[wp.vec3]
):
    i = wp.tid()
    points[i] = 0.5 * (lower[i] + upper[i])


@wp.kernel
def _gather(
    source: wp.array[wp.uint32],
    target: wp.array[wp.uint32],
    order: wp.array[int],
    width: int,
):
    i = wp.tid()
    for k in range(width):
        target[i * width + k] = source[order[i] * width + k]


@wp.kernel
def _scatter(
    source: wp.array[wp.uint32],
    target: wp.array[wp.uint32],
    order: wp.array[int],
    width: int,
):
    i = wp.tid()
    for k in range(width):
        target[order[i] * width + k] = source[i * width + k]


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
            array, workspace, source, row_words(workspace), source.size // array.shape[0]
        )


@dataclass
class _OrderedLaunch:
    query: object
    inputs: list
    results: list
    positions: object
    boxes: bool
    space: Space3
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
                [self.inputs[0].original, self.inputs[1].original, self.positions],
                device=self.device,
            )
        return self.positions

    def gather(self, ids):
        for field in self.inputs:
            wp.launch(
                _gather,
                self.query.size,
                [field.source, field.target, ids, field.width],
                device=self.device,
            )

    def restore(self, ids=None):
        if ids is None:
            ids = self.prepared
        for field in self.results:
            wp.launch(
                _scatter,
                self.query.size,
                [field.source, field.target, ids, field.width],
                device=self.device,
            )

    def __call__(self):
        if self.prepared is not None:
            self.query()
            return
        # Capture Warp operations directly on the query stream. JAX dispatch
        # has its own stream and cannot participate in this Warp capture.
        keys = morton_keys_device(self.space, self.anchors())
        ids = sort_permutation_device(keys, end_bit=self.space.morton_bits)
        self.gather(ids)
        self.query()
        self.restore(ids)


def ordered_launch(query, input_names, order):
    """Wrap one bound launch, preserving its original per-query output order."""
    if input_names[0] not in ("points", "origins", "lower"):
        raise ValueError("Morton ordering requires points, ray origins or query boxes")
    inputs = [_Rows.allocate(array) for array in query.inputs[: len(input_names)]]
    outputs = [_Rows.allocate(array) for array in query.outputs]
    boxes = input_names[0] == "lower"
    positions = wp.empty_like(inputs[0].original) if boxes else inputs[0].original
    sorted_query = replace(
        query,
        inputs=[*(field.workspace for field in inputs), *query.inputs[len(inputs) :]],
    )
    launch = _OrderedLaunch(sorted_query, inputs, outputs, positions, boxes, Space3())
    if order == "presorted":
        # The diagnostic excludes the permutation, gather and restoration.
        anchors = launch.anchors()
        wp.synchronize_stream(wp.get_stream(query.device))
        with jax.default_device(wp.device_to_jax(query.device)):
            plan = morton_order(launch.space, wp.to_jax(anchors))
            launch.prepared = wp.from_jax(plan.indices.block_until_ready())
        launch.gather(launch.prepared)
    return launch
