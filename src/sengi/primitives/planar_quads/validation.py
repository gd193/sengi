"""Certified host predicates for the packed float32 polygon."""
import numpy as np
from numpy.typing import NDArray

from sengi.geometry.plane import cross_component, cross_error, dyadic_corners, subtract_dyadic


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
    errors = cross_error(edges, np.roll(edges, -1, axis=1))
    axes = np.argmax(np.abs(turns[:, 0]), axis=1)
    faces = np.arange(len(corners))
    signs = turns[faces, :, axes] * np.sign(turns[faces, 0, axes, None])
    convex = np.all(signs > errors[faces, :, axes], axis=1)
    opposite = np.any(signs < -errors[faces, :, axes], axis=1)
    if np.any(opposite & (signs[:, 0] > errors[faces, 0, axes])):
        raise ValueError("packed planar quad corners must be strictly convex in cyclic order")

    # A zero coplanarity determinant cannot be certified by a magnitude filter.
    for face, filtered in zip(corners, convex, strict=True):
        a, b, c, d = dyadic_corners(face)
        first = subtract_dyadic(b, a)
        diagonal = subtract_dyadic(c, a)
        last = subtract_dyadic(d, a)
        if sum(cross_component(first, diagonal, axis) * last[axis] for axis in range(3)):
            raise ValueError("packed planar quad corners must be exactly coplanar")
        if filtered:
            continue
        exact_edges = [first, subtract_dyadic(c, b), subtract_dyadic(d, c), subtract_dyadic(a, d)]
        normal = [cross_component(exact_edges[0], exact_edges[1], axis) for axis in range(3)]
        axis = max(range(3), key=lambda i: abs(normal[i]))
        for i in range(4):
            if normal[axis] * cross_component(exact_edges[i], exact_edges[(i + 1) % 4], axis) <= 0:
                raise ValueError("packed planar quad corners must be strictly convex in cyclic order")
