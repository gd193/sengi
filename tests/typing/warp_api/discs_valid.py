"""Filled-disc queries retain planar types and their two-array payload."""
from typing import assert_type

import warp as wp

from sengi import bvh
from sengi.primitives import Discs2
from sengi.primitives.discs.types import DiscItem2, DiscsArrays2, DiscsData2
from sengi.queries import knn, nearest, radius, rays, region


def bind_disc_queries(data: DiscsArrays2) -> None:
    spec = bvh.build(Discs2(), data).spec
    assert_type(nearest.bind(spec), nearest.NearestQuery[DiscsArrays2, DiscsData2, DiscItem2, wp.vec2, wp.vec2])
    assert_type(knn.bind(spec, 2), knn.KnnQuery[DiscsArrays2, DiscsData2, DiscItem2, wp.vec2, wp.vec2])
    assert_type(radius.bind(spec), radius.RadiusQuery[DiscsArrays2, DiscsData2, DiscItem2, wp.vec2, wp.vec2])
    region.bind(spec)
    rays.bind(spec, "first")
    rays.bind(spec, "any")
    rays.bind(spec, "count")
    rays.bind(spec, "all")
