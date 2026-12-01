"""Small host-side helpers for Warp query kernel tests."""

import numpy as np
import warp as wp

from sengi.warp.arrays import validate_device_array, validate_device_payload
from sengi.bvh.device_tree import DeviceTree, validate_device_tree
from sengi.warp.contracts import struct_fields
from sengi.warp.device import configure_query_kernel


def device_payload(schema, host, device):
    """Copy a host tree or geometry into its Warp struct schema."""
    result = schema()
    for name, annotation in struct_fields(schema).items():
        setattr(result, name, wp.array(np.asarray(getattr(host, name)),
                                       dtype=annotation.dtype, device=device))
    if schema is DeviceTree:
        validate_device_tree(result, device=device)
    else:
        validate_device_payload(result, schema, device=device)
    return result


def run_kernel(kernel, dim, inputs, output_specs, *, queries=(), device):
    """Configure and launch a query kernel, returning host NumPy outputs."""
    configure_query_kernel(kernel, *queries)
    outputs = [wp.empty(shape, dtype=dtype, device=device)
               for shape, dtype in output_specs]
    for output in outputs:
        validate_device_array(output, "output", device=device)
    wp.launch(kernel, dim, inputs=inputs, outputs=outputs, device=device)
    return tuple(output.numpy() for output in outputs)
