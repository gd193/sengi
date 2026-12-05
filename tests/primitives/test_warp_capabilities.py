"""Exercise capability resolution through the public bind and prepare entry points."""
from sengi.warp.contracts import CapabilityFamily
from sengi.util.precision import FP32
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from sengi import bvh, queries
from benchmarks.adapters import sengi as adapter
from benchmarks.cases import Case
from sengi.boundary.data import PredicateFeatures, SilhouetteFeatureOps
from sengi.primitives.segments import Segments2
from sengi.boundary.data import BoundaryPreparationOps
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.sampling import MeasureOps, prepare_boundary_sample
from sengi.metrics.nearest import Angular, Euclidean, PredicateContext, Silhouette
from sengi.queries.domain import RayIteratorOps, SingleRayOps
from tests.typing.warp_api.query_extension import Cursor, cone_features, intersect, next_hit, sample
from tests.typing.warp_api.real_extension import ExternalArrays, ExternalPoints


def _source():
    return ExternalArrays(jnp.array([[0., 0., 0.]], dtype=jnp.float32))


def _prepare(data):
    return data


def _pack_core(core, source, tree, packed):
    return packed


_PREPARATION = BoundaryPreparationOps(_prepare, _pack_core)


def _weights(core):
    return jnp.ones(core.positions.shape[:1], dtype=jnp.float32)


_MEASURE = MeasureOps(sample, _weights)


@dataclass(frozen=True)
class SamplingPoints(ExternalPoints):
    boundary_preparation = _PREPARATION
    measure = CapabilityFamily(lambda arithmetic: _MEASURE)


def test_sampling_only_uses_the_same_declared_and_explicit_records():
    source = _source()
    index = bvh.build(SamplingPoints(), source)
    prepared = prepare_boundary(index, source, silhouettes=False)
    explicit = prepare_boundary(index, source, silhouettes=False, preparation=_PREPARATION)
    assert prepared.core is explicit.core is index.data.geometry
    assert prepared.silhouette is None

    metadata = prepare_boundary_sample(index.spec, prepared)
    explicit_metadata = prepare_boundary_sample(index.spec, prepared, _MEASURE)
    np.testing.assert_array_equal(metadata.node_weight, explicit_metadata.node_weight)
    query = queries.boundary_sample.bind(index.spec)
    assert query is queries.boundary_sample.bind(index.spec, measure=_MEASURE)
    point, normal, pdf, idx, status = jax.jit(query)(metadata, jnp.zeros(3), 1., jnp.zeros(3))
    np.testing.assert_array_equal(point, [0., 0., 0.])
    np.testing.assert_array_equal(normal, [0., 1., 0.])
    np.testing.assert_array_equal([pdf, idx, status], [1., 0., 1.])


@dataclass(frozen=True)
class DualRayPoints(ExternalPoints):
    ray = CapabilityFamily(lambda arithmetic: SingleRayOps(intersect))
    ray_iterator = CapabilityFamily(lambda arithmetic: RayIteratorOps(Cursor, next_hit))


@pytest.mark.parametrize("mode", ["first", "any", "all", "count"])
def test_ray_auto_selection_prioritizes_the_record_for_each_mode(mode):
    primitive = DualRayPoints()
    spec = bvh.IndexSpec(primitive)
    preferred = primitive.ray.specialize(FP32) if mode in ("first", "any") else primitive.ray_iterator.specialize(FP32)
    other = primitive.ray_iterator.specialize(FP32) if preferred is primitive.ray.specialize(FP32) else primitive.ray.specialize(FP32)
    query = queries.rays.bind(spec, mode)
    assert query is queries.rays.bind(spec, mode, ops=preferred)
    assert query is not queries.rays.bind(spec, mode, ops=other)

    # The presence of another valid record cannot hide the malformed preferred one.
    attribute = "ray" if preferred is primitive.ray.specialize(FP32) else "ray_iterator"
    malformed = type("MalformedRayPoints", (DualRayPoints,), {attribute: None})()
    with pytest.raises(TypeError, match=type(preferred).__name__):
        queries.rays.bind(bvh.IndexSpec(malformed), mode)
    queries.rays.bind(bvh.IndexSpec(malformed), mode, ops=other)


def _prepare_core(primitive):
    data = _source()
    return prepare_boundary(bvh.build(primitive, data), data, silhouettes=False)


@pytest.mark.parametrize(("attribute", "record", "bind"), [
    ("euclidean", "EuclideanOps", lambda p: Euclidean().bind(p, FP32)),
    ("endpoints", "EndpointOps", lambda p: Angular().bind(p, FP32)),
    ("adjacent_normals", "AdjacentNormalOps",
     lambda p: Silhouette().bind(p, PredicateContext(wp.vec3), FP32)),
    ("region", "RegionIntersectionPolicy", lambda p: queries.region.bind(bvh.IndexSpec(p))),
    ("classification", "ClassificationOps", lambda p: queries.classification.bind(bvh.IndexSpec(p))),
    ("measure", "MeasureOps", lambda p: queries.boundary_sample.bind(bvh.IndexSpec(p))),
    ("silhouette_features", "SilhouetteFeatureOps", lambda p: queries.silhouette.bind(bvh.IndexSpec(p))),
    ("boundary_preparation", "BoundaryPreparationOps", _prepare_core),
    ("robin_geometry", "RobinGeometryOps", lambda p: queries.robin_radius.bind(bvh.IndexSpec(p))),
])
def test_missing_and_malformed_declarations_fail_at_bind_time(attribute, record, bind):
    for primitive in (ExternalPoints(), type("MalformedPoints", (ExternalPoints,), {attribute: None})()):
        with pytest.raises(TypeError, match=record):
            bind(primitive)


@pytest.mark.parametrize(("factory", "record"), [
    (Euclidean.with_ops, "EuclideanOps"),
    (Angular.with_endpoints, "EndpointOps"),
    (Silhouette.with_adjacent_normals, "AdjacentNormalOps"),
    (Euclidean.with_robin_geometry, "RobinGeometryOps"),
])
@pytest.mark.parametrize("invalid", [None, object()])
def test_explicit_override_requires_a_capability_record(factory, record, invalid):
    with pytest.raises(TypeError, match=record):
        factory(invalid)


def test_ray_alternatives_name_both_supported_records():
    for primitive, ops in ((ExternalPoints(), None), (DualRayPoints(), object())):
        with pytest.raises(TypeError, match="SingleRayOps.*RayIteratorOps"):
            queries.rays.bind(bvh.IndexSpec(primitive), ops=ops)


@dataclass(frozen=True)
class IteratorRayPoints(ExternalPoints):
    ray_iterator = DualRayPoints.ray_iterator


@pytest.mark.parametrize("query", sorted(adapter.RAY_MODES))
def test_benchmark_supports_iterator_only_rays(monkeypatch, query):
    primitive = IteratorRayPoints()
    monkeypatch.setitem(adapter.PRIMITIVES, "points3", primitive)
    case = Case(query, "fixture", "tiny")
    assert adapter.support(case, "points3", False) is None
    queries.rays.bind(bvh.IndexSpec(primitive), adapter.RAY_MODES[query])


def test_capability_records_reject_invalid_native_at_construction():
    primitive = Segments2()
    features = primitive.silhouette_features
    feature = features.feature_spec.primitive
    args = features.build, features.feature_spec, features.schema
    records = (
        Euclidean().bind(primitive, FP32).viewpoint[0],
        primitive.euclidean.specialize(FP32), primitive.endpoints, feature.adjacent_normals,
        DualRayPoints.ray.specialize(FP32), DualRayPoints.ray_iterator.specialize(FP32),
        primitive.region.specialize(FP32), primitive.classification.specialize(FP32), primitive.measure.specialize(FP32), primitive.robin_geometry, features.schema,
        SilhouetteFeatureOps(*args), PredicateFeatures(*args, predicate=features.predicate),
        cone_features, features,
    )
    for record in records:
        with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
            replace(record, native=False)
