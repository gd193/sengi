"""Device output writers for sorted kNN results."""
from functools import lru_cache

import warp as wp

from sengi.warp.arrays import store_flat


@lru_cache(maxsize=None)
def id_writer(ops, candidates, State, k):
    get_score, get_id = candidates.score, candidates.item_id
    flat = k > 16
    uses_heap = not candidates.small

    @wp.func
    def emit_ids(state: wp.ref[State], count: int,
                 out_score: wp.array2d(dtype=wp.float32), out_id: wp.array2d(dtype=wp.int32), row: int):
        # Heap entries use indexed local storage. Flat output addresses can
        # obscure its aliasing, so keep conversion failures in a register.
        invalid_distance = bool(False)
        for slot in range(wp.static(k)):
            distance = wp.inf
            index = int(-1)
            if slot < count:
                distance = wp.static(ops.to_distance)(wp.static(get_score)(state.candidates, slot))
                index = wp.static(get_id)(state.candidates, slot)
                if not wp.isfinite(distance) or distance < 0.0:
                    if wp.static(uses_heap):
                        invalid_distance = True
                    else:
                        state.failed = True
            if wp.static(flat):
                # FFI outputs are dense; static strides reduce address registers
                # for larger lists without changing their public (batch, k) shape.
                store_flat(out_score.ptr, row*wp.static(k)+slot, distance)
                store_flat(out_id.ptr, row*wp.static(k)+slot, index)
            else:
                out_score[row, slot] = distance
                out_id[row, slot] = index
        if wp.static(uses_heap):
            if invalid_distance:
                state.failed = True
        if state.failed:
            count = 0
            for slot in range(wp.static(k)):
                store_flat(out_score.ptr, row*wp.static(k)+slot, wp.inf)
                store_flat(out_id.ptr, row*wp.static(k)+slot, -1)
        status = wp.where(state.failed, -1, wp.where(count > 0, 1, 0))
        return count, status

    return emit_ids


@lru_cache(maxsize=None)
def selected_result_writer(primitive, ops, candidates, State, Payload, k, policy):
    Query, Geometry = ops.query_type, primitive.data_type
    Result = policy.result_type if policy is not None else primitive.space.point_type
    build = policy.build if policy is not None else None
    retain_item = policy is not None and policy.consumes_item
    get_score, get_id, get_payload = candidates.score, candidates.item_id, candidates.payload

    @wp.func
    def emit_neighbor(query: Query, geometry: Geometry, state: wp.ref[State], count: int,
                      out_score: wp.array2d(dtype=wp.float32),
                      out_result: wp.array2d(dtype=Result), row: int, index: int):
        value = wp.inf
        result = Result()
        if index < count:
            value = wp.static(ops.to_distance)(wp.static(get_score)(state.candidates, index))
            payload = Payload()
            wp.static(get_payload)(state.candidates, index, payload)
            point = wp.static(ops.finalize)(query, geometry, payload.candidate)
            if not wp.isfinite(value) or value < 0.0 or not wp.isfinite(point):
                state.failed = True
            elif wp.static(build is None):
                result = point
            else:
                original_id = wp.static(get_id)(state.candidates, index)
                if wp.static(retain_item):
                    result = wp.static(build)(query, payload.item, original_id, point, value)
                else:
                    result = wp.static(build)(original_id, point)
        store_flat(out_score.ptr, row * wp.static(k) + index, value)
        store_flat(out_result.ptr, row * wp.static(k) + index, result)

    @wp.func
    def emit(query: Query, geometry: Geometry, state: wp.ref[State], count: int,
             out_score: wp.array2d(dtype=wp.float32), out_result: wp.array2d(dtype=Result), row: int):
        if wp.static(candidates.small):
            for index in range(wp.static(k)):
                emit_neighbor(query, geometry, state, count, out_score, out_result, row, index)
        else:
            index = int(0)
            while index < wp.static(k):
                emit_neighbor(query, geometry, state, count, out_score, out_result, row, index)
                index += 1
        if state.failed:
            count = 0
            padding = int(0)
            while padding < wp.static(k):
                store_flat(out_score.ptr, row * wp.static(k) + padding, wp.inf)
                store_flat(out_result.ptr, row * wp.static(k) + padding, Result())
                padding += 1
        return count, wp.where(state.failed, -1, wp.where(count > 0, 1, 0))

    return emit
