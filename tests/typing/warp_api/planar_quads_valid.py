"""Both declared and explicit planar quad capability bindings."""
from sengi import bvh
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.sampling import prepare_boundary_sample
from sengi.metrics.nearest import Euclidean
from sengi.primitives import PlanarQuads3
from sengi.primitives.planar_quads.types import PlanarQuadsArrays3
from sengi.queries import (
    boundary_sample, classification, knn, nearest, radius, rays, region, region_classify,
    robin_radius, silhouette, star_radius,
)


def bind_quad_queries(data: PlanarQuadsArrays3) -> None:
    primitive = PlanarQuads3()
    index = bvh.build(primitive, data)
    spec = index.spec
    boundary = prepare_boundary(index, data)
    prepare_boundary_sample(spec, boundary, primitive.measure)
    nearest.bind(spec)
    knn.bind(spec, 4)
    radius.bind(spec)
    rays.bind(spec, "first", ops=primitive.ray)
    rays.bind(spec, "any")
    rays.bind(spec, "count")
    rays.bind(spec, "all")
    region.bind(spec, primitive.region)
    classification.bind(spec, primitive.classification)
    region_classify.bind(spec)
    region_classify.bind(spec, primitive.region)
    region_classify.bind(spec, classify_policy=primitive.classification)
    region_classify.bind(spec, primitive.region, primitive.classification)
    boundary_sample.bind(spec, primitive.measure)
    silhouette.bind(spec, features=primitive.silhouette_features)
    star_radius.bind(spec, features=primitive.silhouette_features)
    robin_radius.bind(spec, Euclidean().bind_robin(primitive))
