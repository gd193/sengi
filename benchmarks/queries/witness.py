"""Independent CUDA checks of disputed original IDs against the input geometry."""

import numpy as np
import warp as wp


@wp.func
def _edge(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    if wp.dot(d, d) == 0.0:
        return a
    return a + wp.clamp(wp.dot(p - a, d) / wp.dot(d, d), 0.0, 1.0) * d


@wp.func
def _project(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # Classify the closest feature locally. Squared distances to two edges
    # can round to the same float for a far query near a vertex's bisector.
    ab, bc, ca = b - a, c - b, a - c
    # Segment and point witnesses repeat b. A contracted cross product of
    # two identical vectors can leave a nonzero rounding residual.
    if wp.length_sq(bc) == 0.0:
        return _edge(p, a, b)
    n = wp.cross(ab, c - a)
    if wp.dot(n, n) == 0.0:
        # A collinear hull (also used for point and segment witnesses).
        if wp.length_sq(ab) >= wp.max(wp.length_sq(bc), wp.length_sq(ca)):
            return _edge(p, a, b)
        if wp.length_sq(bc) >= wp.length_sq(ca):
            return _edge(p, b, c)
        return _edge(p, c, a)
    pa, pb, pc = p - a, p - b, p - c
    if wp.dot(pa, ab) <= 0.0 and wp.dot(pa, ca) >= 0.0:
        return a
    if wp.dot(pb, bc) <= 0.0 and wp.dot(pb, ab) >= 0.0:
        return b
    if wp.dot(pc, ca) <= 0.0 and wp.dot(pc, bc) >= 0.0:
        return c
    if wp.dot(wp.cross(ab, pa), n) <= 0.0 and wp.dot(pa, ab) >= 0.0 and wp.dot(pb, ab) <= 0.0:
        return _edge(p, a, b)
    if wp.dot(wp.cross(bc, pb), n) <= 0.0 and wp.dot(pb, bc) >= 0.0 and wp.dot(pc, bc) <= 0.0:
        return _edge(p, b, c)
    if wp.dot(wp.cross(ca, pc), n) <= 0.0 and wp.dot(pc, ca) >= 0.0 and wp.dot(pa, ca) <= 0.0:
        return _edge(p, c, a)
    return p - n * (wp.dot(pa, n) / wp.dot(n, n))


@wp.kernel
def _check(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    c: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    scores: wp.array[float],
    ray: int,
    squared: int,
    has_point: int,
    tolerance: float,
    failure: wp.array[int],
):
    i = wp.tid()
    p = positions[i]
    if ray:
        p = p + scores[i] * directions[i]
    q = _project(p, a[i], b[i], c[i])
    d = wp.length(p - q)
    if squared:
        d = wp.length_sq(p - q)
    ok = wp.abs(d - scores[i]) <= tolerance * (1.0 + wp.abs(scores[i]))
    if ray:
        ok = d <= tolerance * (1.0 + wp.length(p))
    # Distinguish an invalid primitive witness from a disagreement about
    # the projection coordinates on that primitive. Neither is a pass.
    code = 0
    if has_point:
        reported = points[i]
        on_face = _project(reported, a[i], b[i], c[i])
        ok = ok and wp.length(reported - on_face) <= tolerance * (1.0 + wp.length(reported))
        ok = ok and wp.abs(wp.length(p - reported) - scores[i]) <= tolerance * (1.0 + wp.abs(scores[i]))
        if wp.length(q - reported) > tolerance * (1.0 + wp.length(q)):
            code = 2
    if not ok:
        code = 1
    failure[i] = code


def triangle_score_kernel(query):
    """Use one configured kernel for all chunks of a disputed batch."""
    from sengi.warp.device import configure_query_kernel

    ops = query.ops
    Data = query.primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(data: Data, positions: wp.array[wp.vec3], scores: wp.array[float],
                 distances: wp.array[float]):
        i = wp.tid()
        _candidate, score = wp.static(ops.evaluate)(positions[i], data, i, 3.4028234e38)
        scores[i] = score
        distances[i] = wp.static(ops.to_distance)(score)

    return configure_query_kernel(evaluate, query)


def triangle_scores(evaluate, primitive, geometry, points, ids, device):
    """Re-evaluate selected triangle slots in the query's score domain."""
    import jax

    from sengi.warp.contracts import struct_fields

    # Gather only occupied slots. The primitive owns packing, including edge data.
    vertices = geometry.arrays["vertices"][geometry.arrays["faces"][ids]].reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    with jax.default_device(wp.device_to_jax(device)):
        source = jax.block_until_ready(primitive.indexed(vertices, faces))
    data = primitive.data_type()
    for name, field in struct_fields(primitive.data_type).items():
        setattr(data, name, wp.from_jax(getattr(source, name), dtype=field.dtype))
    scores = wp.empty(len(ids), dtype=float, device=device)
    distances = wp.empty_like(scores)
    wp.launch(evaluate, len(ids), inputs=[data, wp.array(points, dtype=wp.vec3, device=device)],
              outputs=[scores, distances], device=device)
    return scores.numpy(), distances.numpy()


def check_knn_order(case, geometry, inputs, out, ok, ordered, details):
    """Only restore a row when exact conversion and internal score order both hold."""
    from benchmarks.adapters.sengi import PRIMITIVES, bound_query
    from sengi import bvh

    ids, distance = out["id"], out["distance"]
    rows = np.flatnonzero(ok & ~ordered)
    if not len(rows):
        return
    device = wp.get_device()
    if not device.is_cuda:
        raise ValueError("kNN score checks require CUDA")
    primitive = PRIMITIVES[geometry.primitive]
    evaluate = triangle_score_kernel(bound_query(case, bvh.IndexSpec(primitive)))
    for start in range(0, len(rows), 4096):
        group = rows[start:start + 4096]
        row, col = np.nonzero(ids[group] >= 0)
        slots = group[row], col
        score, replay = triangle_scores(
            evaluate, primitive, geometry, inputs["points"][slots[0]], ids[slots], device
        )
        scores = np.full((len(group), ids.shape[1]), np.inf, np.float32)
        scores[row, col] = score
        ordered[group] = (scores[:, :-1] <= scores[:, 1:]).all(axis=1)
        invalid = ~np.isfinite(score) | (score < 0) | (replay != distance[slots])
        ordered[group[row[invalid]]] = False
        if start == 0:
            details["knn_score_witness"] = [
                {"row": int(i), "scores": s[np.isfinite(s)].tolist()}
                for i, s in zip(group[:16], scores[:16], strict=True)
            ]


def witness_failures(case, geometry, inputs, answer, other, tolerance):
    """Check each differing, occupied slot. Host work only gathers witness inputs."""
    ids = answer["id"]
    mask = (ids >= 0) & (other["id"] >= 0) & (ids != other["id"])
    if case.query == "all_hits":
        # A distance permutation can preserve both the sorted crossing times
        # and every ID. Check the actual pair, including retained overflow hits.
        mask = (ids >= 0) & (
            (ids != other["id"])
            | ~np.isclose(answer["distance"], other["distance"], atol=tolerance, rtol=tolerance)
        )
    if "point" in answer:
        mask |= (
            (ids >= 0)
            & (other["id"] >= 0)
            & (np.abs(answer["point"] - other["point"]) > tolerance).any(axis=1)
        )
    if not mask.any():
        return {}
    device = wp.get_device()
    if not device.is_cuda:
        raise ValueError("disputed primitive IDs require independent CUDA validation")
    arrays = geometry.arrays
    ray = "origins" in inputs
    failures = {"id": [], "point": []}

    def upload(values):
        if values.shape[1] == 2:
            values = np.pad(values, ((0, 0), (0, 1)))
        return wp.array(values, dtype=wp.vec3, device=device)

    for start in range(0, len(ids), 65536):
        indices = np.nonzero(mask[start : start + 65536])
        rows = indices[0] + start
        if not len(rows):
            continue
        slots = (rows, *indices[1:])
        index = ids[slots]
        if geometry.primitive == "triangles":
            a, b, c = (upload(arrays["vertices"][v]) for v in arrays["faces"][index].T)
        elif geometry.primitive.startswith("points"):
            a = b = c = upload(arrays["points"][index])
        else:
            a = upload(arrays["starts"][index])
            b = c = upload(arrays["ends"][index])
        p = upload(inputs["origins" if ray else "points"][rows])
        failure = wp.empty(len(rows), dtype=int, device=device)
        wp.launch(
            _check,
            len(rows),
            inputs=[
                a,
                b,
                c,
                p,
                upload(inputs["directions"][rows]) if ray else p,
                upload(answer["point"][rows]) if "point" in answer else p,
                wp.array(answer["distance"][slots], dtype=float, device=device),
                int(ray),
                int(case.query == "knn" and geometry.primitive.startswith("points")),
                int("point" in answer),
                tolerance,
                failure,
            ],
            device=device,
        )
        codes = failure.numpy()
        for field, code in (("id", 1), ("point", 2)):
            if np.any(codes == code):
                failures[field].append(rows[codes == code])
    return {field: np.unique(np.concatenate(parts)) for field, parts in failures.items() if parts}
