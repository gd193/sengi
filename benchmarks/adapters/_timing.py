"""Resident Warp launches timed with CUDA graph events."""

from dataclasses import dataclass

import jax
import numpy as np
import warp as wp
from warp.types import is_array

from sengi.bvh.device_tree import validate_packed_node_layout
from sengi.warp.arrays import validate_device_array


@dataclass
class Launch:
    kernel: object
    inputs: list
    outputs: list
    size: int
    device: object
    block_dim: int

    def __call__(self):
        wp.launch(
            self.kernel,
            self.size,
            inputs=self.inputs,
            outputs=self.outputs,
            device=self.device,
            block_dim=self.block_dim,
        )


def bind_kernel(kernel, parameters, inputs, size, device, block_dim, shapes=None):
    output_types = parameters[len(inputs) :]
    output_shapes = shapes or ((size,),) * len(output_types)
    outputs = [
        wp.empty(shape, dtype=arg_type.dtype, device=device)
        for shape, (_, arg_type) in zip(output_shapes, output_types, strict=True)
    ]
    resident = []
    arrays = {}
    for value, (name, arg_type) in zip(inputs, parameters[: len(inputs)], strict=True):
        if isinstance(value, jax.Array):
            value = wp.from_jax(value, dtype=arg_type.dtype)
        elif isinstance(value, np.ndarray):
            value = wp.array(value, dtype=arg_type.dtype, device=device)
        if is_array(arg_type):
            validate_device_array(value, name, device=device)
            arrays[name] = value
        resident.append(value)
    if "tree_packed_nodes" in arrays:
        validate_packed_node_layout(arrays["tree_packed_nodes"], arrays["tree_node_lower"].shape[0])
    return Launch(kernel, resident, outputs, size, device, block_dim)


def measure(launch, options):
    device = launch.device
    if not device.is_cuda:
        raise ValueError("resident query timing requires a CUDA GPU")
    samples = []
    with wp.ScopedDevice(device):
        for _ in range(max(1, options.warmups)):
            launch()
        with wp.ScopedCapture(device=device) as capture:
            for _ in range(options.launches):
                launch()
        wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
        start, stop = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
        for _ in range(options.repeats):
            wp.record_event(start)
            wp.capture_launch(capture.graph)
            wp.record_event(stop)
            wp.synchronize_event(stop)
            samples.append(wp.get_event_elapsed_time(start, stop) / options.launches)
    return tuple(array.numpy() for array in launch.outputs), samples


def describe(launch, options):
    device = launch.device
    return {
        "device": str(device),
        "device_model": device.name,
        "timing_scope": "resident kernel",
        "instrumentation": "CUDA graph events",
        "block_dim": launch.block_dim,
        "launches": options.launches,
        "repeats": options.repeats,
        "warmups": max(1, options.warmups),
    }


def dtypes(arrays):
    return ", ".join(sorted({str(array.dtype) for array in arrays.values()}))
