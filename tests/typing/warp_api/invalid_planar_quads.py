"""Planar quads do not declare item endpoints, normals or a ray iterator."""
from sengi.util.precision import FP32
import warp as wp

from sengi.metrics.nearest import Angular, PredicateContext, Silhouette
from sengi.primitives import PlanarQuads3
from sengi.primitives.planar_quads.types import PlanarQuadItem3, PlanarQuadsArrays3, PlanarQuadsData3
from sengi.queries.domain import RayIteratorPrimitive


def iterator_required(
    primitive: RayIteratorPrimitive[PlanarQuadsArrays3, PlanarQuadsData3, PlanarQuadItem3, wp.vec3, int],
) -> None:
    pass


def missing() -> None:
    primitive = PlanarQuads3()
    Angular().bind(primitive, FP32)  # expect: reportArgumentType
    Silhouette().bind(primitive, PredicateContext(wp.vec3), FP32)  # expect: reportArgumentType
    iterator_required(primitive)  # expect: reportArgumentType
