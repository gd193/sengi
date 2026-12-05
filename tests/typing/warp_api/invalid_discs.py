"""Filled discs declare only their supported capabilities."""
from sengi.util.precision import FP32
import warp as wp

from sengi import bvh
from sengi.boundary.prepare import prepare_boundary
from sengi.metrics.nearest import Angular, Euclidean, PredicateContext, Silhouette
from sengi.primitives import Discs2
from sengi.primitives.discs.types import DiscItem2, DiscsArrays2, DiscsData2
from sengi.queries import boundary_sample, classification, silhouette
from sengi.queries.domain import RayIteratorPrimitive


def iterator_required(primitive: RayIteratorPrimitive[DiscsArrays2, DiscsData2, DiscItem2, wp.vec2, int]) -> None:
    pass


def missing(source: DiscsArrays2) -> None:
    primitive = Discs2()
    index = bvh.build(primitive, source)
    Angular().bind(primitive, FP32)  # expect: reportArgumentType
    Silhouette().bind(primitive, PredicateContext(wp.vec2), FP32)  # expect: reportArgumentType
    iterator_required(primitive)  # expect: reportArgumentType
    prepare_boundary(index, source, silhouettes=False)  # expect: reportCallIssue # expect: reportArgumentType
    classification.bind(index.spec)  # expect: reportCallIssue # expect: reportArgumentType
    boundary_sample.bind(index.spec)  # expect: reportCallIssue # expect: reportArgumentType
    silhouette.bind(index.spec)  # expect: reportCallIssue # expect: reportArgumentType
    Euclidean().bind_robin(primitive, FP32)  # expect: reportArgumentType
