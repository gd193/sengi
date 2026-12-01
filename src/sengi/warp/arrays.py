"""Native array access preserves the existing load/store addressing ABI."""
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import warp as wp
from warp.types import is_array, type_is_struct, type_size_in_bytes, types_equal

from sengi.warp.contracts import device_type_alignment, struct_fields


def validate_device_array(value: object, name: str = "array", *, device: Any = None) -> None:
    """Check the concrete array's own storage and, when supplied, its device."""
    if not isinstance(value, wp.array) or value.device is None:
        raise ValueError(f"{name} must be a contiguous Warp array")
    if device is not None and value.device != wp.get_device(device):
        raise ValueError(f"{name} is on {value.device}, expected {device}")
    if not value.size:
        return
    stride = type_size_in_bytes(value.dtype)
    for extent, actual in zip(reversed(value.shape), reversed(value.strides), strict=True):
        if extent > 1 and actual != stride:
            raise ValueError(f"{name} must be a contiguous Warp array")
        stride *= extent
    if not value.ptr or value.ptr % device_type_alignment(value.dtype):
        raise ValueError(f"{name} must have a non-null, naturally aligned base address")


def validate_device_payload(value: object, struct_type: Any, *, device: Any) -> None:
    """Check all array fields in a Warp device payload before a caller launch."""
    device = wp.get_device(device)

    def validate_fields(payload: object, schema: Any, prefix: str) -> None:
        for field, declaration in struct_fields(schema).items():
            name = f"{prefix}.{field}"
            if is_array(declaration):
                member = getattr(payload, field)
                validate_device_array(member, name, device=device)
                if member.ndim != declaration.ndim or not types_equal(
                    wp.array(dtype=member.dtype, ndim=member.ndim), declaration
                ):
                    raise ValueError(f"{name} must match its declared Warp array type")
            elif type_is_struct(declaration):
                validate_fields(getattr(payload, field), declaration, name)

    validate_fields(value, struct_type, "payload")


def pack_device_payload_array(
    values: Sequence[object], struct_type: Any, *, device: Any
) -> wp.array:
    """Validate embedded buffers on their original host structs, then pack them."""
    payloads = tuple(values)
    for value in payloads:
        validate_device_payload(value, struct_type, device=device)
    return wp.array(payloads, dtype=struct_type, device=device)


@lru_cache(maxsize=None)
def array_reader(dtype):
    """Bind the native indexed read to a concrete element type."""
    @wp.func_native("return bvh::load_array(values, index);")
    def load_array(values: wp.array[dtype], index: int) -> dtype: ...

    return load_array


@wp.func_native("bvh::store_array(values, index, value);")
def store_array(values: Any, index: Any, value: Any): ...


@wp.func_native("bvh::store_flat(ptr, index, value);")
def store_flat(ptr: wp.uint64, index: Any, value: Any): ...
