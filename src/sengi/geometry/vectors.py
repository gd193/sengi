"""Warp coordinate embeddings for geometric bounds."""
from collections.abc import Callable
from typing import Any

import warp as wp


@wp.func
def _embed_vec2(value: wp.vec2) -> wp.vec3:
    return wp.vec3(value[0], value[1], 0.0)


@wp.func
def _embed_vec3(value: wp.vec3) -> wp.vec3:
    return value


def vec3_embedding(dimension: int) -> Callable[[Any], wp.vec3]:
    """Select the Warp embedding for 2D or 3D coordinates at bind time."""
    if dimension == 2:
        return _embed_vec2
    if dimension == 3:
        return _embed_vec3
    raise ValueError("vec3 embedding supports 2D or 3D")
