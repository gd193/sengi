"""Warp geometry helpers."""
from __future__ import annotations

import warp as wp


@wp.func
def boxes_overlap(a_lo: wp.vec3, a_hi: wp.vec3, b_lo: wp.vec3, b_hi: wp.vec3) -> bool:
    return (a_lo[0] <= b_hi[0] and b_lo[0] <= a_hi[0]
            and a_lo[1] <= b_hi[1] and b_lo[1] <= a_hi[1]
            and a_lo[2] <= b_hi[2] and b_lo[2] <= a_hi[2])


@wp.func
def box_contains_point(p: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> bool:
    """Test whether a point is in the closed box."""
    return (lo[0] <= p[0] and p[0] <= hi[0] and
            lo[1] <= p[1] and p[1] <= hi[1] and
            lo[2] <= p[2] and p[2] <= hi[2])
