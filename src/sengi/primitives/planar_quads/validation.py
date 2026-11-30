"""Certified host predicates for the packed float32 polygon."""
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def _det2(a: Sequence[int], b: Sequence[int], axis: int) -> int:
    u, v = (axis + 1) % 3, (axis + 2) % 3
    return a[u] * b[v] - a[v] * b[u]


def _dyadic_corners(face: NDArray[np.float64]) -> list[list[int]]:
    # Every finite float32 is an integer multiple of 2**-149.
    return [[int(float(x) * 2**149) for x in corner] for corner in face]


def _subtract(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return [x - y for x, y in zip(a, b, strict=True)]


def validate_faces(items: NDArray[np.float32]) -> None:
    """Require coplanarity and four nonzero, consistently oriented turns."""
    corners = items.astype(np.float64)
    edges = np.roll(corners, -1, axis=1) - corners
    ab, da = edges[:, 0], edges[:, 3]
    ac = corners[:, 2] - corners[:, 0]
    ad = -da
    bd = corners[:, 3] - corners[:, 1]
    scale = np.maximum(np.max(np.abs(edges), axis=(1, 2)),
                       np.maximum(np.max(np.abs(ac), axis=1), np.max(np.abs(bd), axis=1)))
    det = np.sum(np.cross(ab, ac) * ad, axis=1)
    # The computed scale differs from L by at most one binary64 rounding.
    # 256u64 L^3 covers the determinant error and the comparison's rounding.
    reject = np.abs(det) > (2.0**-18 + 2.0**-45) * scale**3
    if np.any(reject):
        raise ValueError("packed planar quad corners must be exactly coplanar")

    turns = np.cross(edges, np.roll(edges, -1, axis=1))
    # A single projected component suffices for a coplanar polygon.
    errors = _cross_error(edges, np.roll(edges, -1, axis=1))
    axes = np.argmax(np.abs(turns[:, 0]), axis=1)
    faces = np.arange(len(corners))
    signs = turns[faces, :, axes] * np.sign(turns[faces, 0, axes, None])
    convex = np.all(signs > errors[faces, :, axes], axis=1)
    opposite = np.any(signs < -errors[faces, :, axes], axis=1)
    if np.any(opposite & (signs[:, 0] > errors[faces, 0, axes])):
        raise ValueError("packed planar quad corners must be strictly convex in cyclic order")

    # A zero coplanarity determinant cannot be certified by a magnitude filter.
    for face, filtered in zip(corners, convex, strict=True):
        a, b, c, d = _dyadic_corners(face)
        first = _subtract(b, a)
        diagonal = _subtract(c, a)
        last = _subtract(d, a)
        if sum(_det2(first, diagonal, axis) * last[axis] for axis in range(3)):
            raise ValueError("packed planar quad corners must be exactly coplanar")
        if filtered:
            continue
        exact_edges = [first, _subtract(c, b), _subtract(d, c), _subtract(a, d)]
        normal = [_det2(exact_edges[0], exact_edges[1], axis) for axis in range(3)]
        axis = max(range(3), key=lambda i: abs(normal[i]))
        for i in range(4):
            if normal[axis] * _det2(exact_edges[i], exact_edges[(i + 1) % 4], axis) <= 0:
                raise ValueError("packed planar quad corners must be strictly convex in cyclic order")


def _cross_error(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    a, b = np.abs(a), np.abs(b)
    return 2.0**-48 * np.roll(a * np.roll(b, -1, axis=-1) + np.roll(a, -1, axis=-1) * b,
                              -1, axis=-1)


def facet_normals(facets: NDArray[np.float32]) -> NDArray[np.float64]:
    """Return widened, consistently oriented twice-area vectors for triangles."""
    a, b, c = facets.astype(np.float64).transpose(1, 0, 2)
    u, v = b - a, c - b
    normals = np.cross(u, v)
    errors = _cross_error(u, v)
    ambiguous = errors > 2.0**-40 * np.abs(normals)
    for i in np.flatnonzero(np.any(ambiguous, axis=1)):
        x, y, z = _dyadic_corners(facets[i].astype(np.float64))
        ab, bc = _subtract(y, x), _subtract(z, y)
        for axis in np.flatnonzero(ambiguous[i]):
            normals[i, axis] = float(_det2(ab, bc, int(axis))) * 2.0**-298
    return normals
