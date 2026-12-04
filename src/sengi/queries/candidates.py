"""Static kNN candidate storage and its matching native ABI."""
import ctypes
from dataclasses import dataclass
from functools import lru_cache

import warp as wp
from warp.types import type_size_in_bytes

from sengi.warp.contracts import device_type_alignment
from sengi.util.headers import native_options, package_headers


REGISTER_LIMIT = 64


@dataclass(frozen=True)
class CandidateFunctions:
    storage: type
    add: wp.Function
    limit: wp.Function
    sort: wp.Function
    score: wp.Function
    item_id: wp.Function
    count: wp.Function
    small: bool
    build_options: wp.ModuleBuildOptions


@dataclass(frozen=True)
class PayloadCandidates(CandidateFunctions):
    payload: wp.Function


_CANDIDATE_HEADERS = package_headers(
    "queries", "knn_candidates.h", dependencies=("bvh/traversal/native/traversal.h",),
)


@lru_cache(maxsize=None)
def candidate_functions(k: int, payload_type=()):
    tracked = payload_type != ()
    size, alignment = 0, 1
    if tracked:
        size = type_size_in_bytes(payload_type)
        alignment = device_type_alignment(payload_type)
    # Budget score, ID and payload words together for the unrolled list.
    small = k <= REGISTER_LIMIT if not tracked else k * (8 + size) <= 256
    fields = ([("scores", ctypes.c_float*k), ("ids", ctypes.c_int32*k)] if small
              else [("entries", ctypes.c_uint64*k)])
    if tracked and not small:
        fields.insert(0, ("payload_indices", ctypes.c_int32*k))
    fields.append(("size", ctypes.c_int32))
    if tracked:
        # A zero-length field supplies natural alignment on older Python versions.
        carriers = (ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint32,
                    ctypes.c_uint64, ctypes.c_longdouble)
        carrier = next((t for t in carriers if ctypes.alignment(t) == alignment), ctypes.c_uint8)
        class OpaquePayload(ctypes.Structure):
            _align_ = alignment
            _fields_ = [("alignment", carrier * 0), ("bytes", ctypes.c_uint8 * size)]

        if ctypes.alignment(OpaquePayload) != alignment:
            raise TypeError(f"unsupported kNN payload alignment: {alignment}")
        fields.append(("payloads", OpaquePayload*k))
    name = f"KnnCandidates_{k}_{size}_{alignment}"
    storage = type(name, (ctypes.Structure,), {"_fields_": fields})
    wp.build_experimental.add_native_type(storage, native_name=f"bvh::{name}")

    if tracked:
        @wp.func_native("bvh::knn_insert(candidates, score, index, payload);")
        def add(candidates: wp.ref[storage], score: float, index: int, payload: payload_type): ...

        @wp.func_native("bvh::knn_get_payload(candidates, index, payload);")
        def read_payload(candidates: wp.ref[storage], index: int, payload: wp.ref[payload_type]): ...
    else:
        @wp.func_native("bvh::knn_insert(candidates, score, index);")
        def add(candidates: wp.ref[storage], score: float, index: int): ...

    @wp.func_native("return bvh::knn_limit(candidates, initial);")
    def limit(candidates: wp.ref[storage], initial: float) -> float: ...

    @wp.func_native("bvh::knn_sort(candidates);")
    def sort(candidates: wp.ref[storage]): ...

    @wp.func_native("return bvh::knn_score(candidates, index);")
    def score(candidates: wp.ref[storage], index: int) -> float: ...

    @wp.func_native("return bvh::knn_id(candidates, index);")
    def item_id(candidates: wp.ref[storage], index: int) -> int: ...

    @wp.func_native("return candidates.size;")
    def count(candidates: wp.ref[storage]) -> int: ...

    flag = "true" if small else "false"
    preamble = (f"namespace bvh {{ using {name} = KnnCandidates<{k}, {flag}, {size}, {alignment}>; }}\n"
                f"static_assert(sizeof(bvh::{name}) == {ctypes.sizeof(storage)});\n"
                f"static_assert(alignof(bvh::{name}) == {ctypes.alignment(storage)});\n")
    build = _CANDIDATE_HEADERS.to_build_options().merged(native_options(preamble=preamble))
    args = (storage, add, limit, sort, score, item_id, count, small, build)
    return PayloadCandidates(*args, read_payload) if tracked else CandidateFunctions(*args)
