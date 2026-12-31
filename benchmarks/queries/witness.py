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
    n = wp.cross(b - a, c - a)
    if wp.dot(n, n) > 0.0 and (
        wp.dot(wp.cross(b - a, p - a), n) >= 0.0
        and wp.dot(wp.cross(c - b, p - b), n) >= 0.0
        and wp.dot(wp.cross(a - c, p - c), n) >= 0.0
    ):
        return p - n * (wp.dot(p - a, n) / wp.dot(n, n))
    ab = _edge(p, a, b)
    bc = _edge(p, b, c)
    ca = _edge(p, c, a)
    best = ab
    if wp.length_sq(p - bc) < wp.length_sq(p - best):
        best = bc
    if wp.length_sq(p - ca) < wp.length_sq(p - best):
        best = ca
    return best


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
    valid: wp.array[int],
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
    if has_point:
        ok = ok and wp.length(q - points[i]) <= tolerance * (1.0 + wp.length(q))
    valid[i] = int(ok)


def invalid_rows(case, geometry, inputs, answer, other, tolerance):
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
        return np.empty(0, np.intp)
    device = wp.get_device()
    if not device.is_cuda:
        raise ValueError("disputed primitive IDs require independent CUDA validation")
    arrays = geometry.arrays
    ray = "origins" in inputs
    invalid = []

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
        valid = wp.empty(len(rows), dtype=int, device=device)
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
                valid,
            ],
            device=device,
        )
        invalid.append(rows[valid.numpy() == 0])
    return np.unique(np.concatenate(invalid))
