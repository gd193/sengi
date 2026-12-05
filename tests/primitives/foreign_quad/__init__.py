"""A separately importable convex quad primitive used for extension tests."""
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, NamedTuple

import jax
import numpy as np
from sengi.warp.contracts import CapabilityFamily
import warp as wp

from sengi.geometry.space import Space3
from sengi.metrics.nearest import projected_euclidean
from sengi.warp.contracts import warp_struct
from sengi.util.headers import NativeHeaders


@warp_struct
class QuadData:
    corners: wp.array[wp.vec3]
    facets: wp.array(dtype=wp.vec4i)


Quad = wp.types.matrix(shape=(4, 3), dtype=wp.float32)


@wp.func
def load_quad(data: QuadData, slot: int):
    i = data.facets[slot]
    return wp.matrix_from_rows(data.corners[i[0]], data.corners[i[1]],
                               data.corners[i[2]], data.corners[i[3]])


@wp.func
def quad_bounds(q: Quad):
    return (wp.min(wp.min(q[0], q[1]), wp.min(q[2], q[3])),
            wp.max(wp.max(q[0], q[1]), wp.max(q[2], q[3])))


@wp.func
def closest_on_quad(query: wp.vec3, q: Quad):
    normal = wp.normalize(wp.cross(q[1] - q[0], q[3] - q[0]))
    inside = True
    best = q[0]
    for i in range(4):
        edge = q[(i + 1) % 4] - q[i]
        delta = query - q[i]
        inside = inside and wp.dot(wp.cross(edge, delta), normal) >= 0.
        candidate = q[i] + edge * wp.clamp(wp.dot(delta, edge) / wp.length_sq(edge), 0., 1.)
        if wp.length_sq(query - candidate) < wp.length_sq(query - best):
            best = candidate
    return query - wp.dot(query - q[0], normal) * normal if inside else best


class QuadArrays(NamedTuple):
    corners: jax.Array
    facets: jax.Array


@dataclass(frozen=True)
class PlanarQuads:
    native: ClassVar[NativeHeaders | None] = None
    space = Space3()
    data_type = QuadData
    item_type = Quad
    load = load_quad
    bounds_of_item = quad_bounds
    euclidean = CapabilityFamily(lambda arithmetic: projected_euclidean(
        Space3(), QuadData, load_quad, closest_on_quad, arithmetic=arithmetic))

    def bounds(self, data):
        corners = np.asarray(data.corners)[np.asarray(data.facets)]
        return corners.min(axis=1), corners.max(axis=1)

    def pack(self, data, ids):
        return QuadArrays(data.corners, data.facets[ids])


@wp.func_native("return external_quad::closest(query, item);")
def closest_native(query: wp.vec3, item: Quad) -> wp.vec3: ...


@dataclass(frozen=True)
class NativeQuads(PlanarQuads):
    include = Path(__file__).parent / "native"
    headers = NativeHeaders((include,), ("quad.h",), (include / "quad_helper.h",))
    euclidean = CapabilityFamily(lambda arithmetic, headers=headers: projected_euclidean(
        Space3(), QuadData, load_quad, closest_native, native=headers, arithmetic=arithmetic))


