"""Resolved query defaults share device specializations without merging callbacks."""
from sengi.util.precision import Arithmetic, FP32
from sengi import bvh, queries
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import pytest

wp = pytest.importorskip("warp")

from sengi.metrics.robin import ConvertedScores
from sengi.queries.boundary_sample import bind as bind_boundary_sample
from sengi.queries.robin_radius import bind as bind_robin_radius  # noqa: E402
from sengi.metrics.nearest import Angular, Euclidean, Silhouette
from sengi.queries.domain import SingleRayOps
from sengi.primitives.segments import Segments2, Segments3
from sengi.primitives.silhouette_edges import SilhouetteEdges3
from sengi.primitives.triangles import Triangles3
from sengi.queries.rays import bind as bind_rays
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.queries.star_radius import bind as bind_star_radius
from sengi.warp.contracts import Ray  # noqa: E402


@pytest.mark.parametrize("mode", ["first", "any", "count", "all"])
def test_ray_resolved_defaults_and_options(mode):
    primitive = Segments2()
    query = bind_rays(bvh.IndexSpec(primitive), mode)
    assert query is bind_rays(spec=bvh.IndexSpec(primitive), mode=mode, ops=primitive.ray.specialize(FP32),
                                   exclude=False, stack_capacity=64, block_dim=128)
    assert query is not bind_rays(bvh.IndexSpec(primitive), mode, block_dim=64)
    assert bind_rays(bvh.IndexSpec(primitive), mode, block_dim=64).block_dim == 64
    assert query is not bind_rays(bvh.IndexSpec(primitive), mode, exclude=True)


@pytest.mark.parametrize("block_dim", [64, 128])
@pytest.mark.parametrize("exclude", [False, True])
@pytest.mark.parametrize("mode", ["first", "any", "count", "all"])
def test_ray_kernel_uses_default_spilling(mode, exclude, block_dim):
    query = bind_rays(bvh.IndexSpec(Triangles3()), mode, exclude=exclude, block_dim=block_dim)
    assert "enable_cuda_smem_spilling" not in query.kernel.options


def test_ray_callback_identity():
    primitive = Segments2()

    def callback(value):
        @wp.func(module="unique")
        def intersect(ray: Ray, minimum: float, maximum: float, data: Any,
                      slot: int, half_open: bool, store_times: bool):
            return wp.vec2(wp.static(value), 1.0)
        return intersect

    first, second = callback(1.0), callback(2.0)
    query = bind_rays(bvh.IndexSpec(primitive), ops=SingleRayOps(intersect=first))
    assert query is bind_rays(bvh.IndexSpec(primitive), ops=SingleRayOps(intersect=first))
    assert query is not bind_rays(bvh.IndexSpec(primitive), ops=SingleRayOps(intersect=callback(1.0)))
    assert query.kernel is not bind_rays(bvh.IndexSpec(primitive), ops=SingleRayOps(intersect=second)).kernel


def test_boundary_resolved_defaults_and_host_markers():
    primitive = Segments2()
    metric = Euclidean()
    robin = bind_robin_radius(bvh.IndexSpec(primitive))
    spec = bvh.IndexSpec(primitive)
    assert robin is bind_robin_radius(spec, metric=metric)
    assert robin is bind_robin_radius(spec, metric=Euclidean.with_robin_geometry(primitive.robin_geometry))
    assert robin is bind_robin_radius(bvh.IndexSpec(primitive), policy=metric.bind_robin(primitive, FP32),
                                      core_host_type=object, feature_host_type=tuple)
    assert robin is not bind_robin_radius(bvh.IndexSpec(primitive), block_dim=128)
    assert robin.kernel is not bind_robin_radius(bvh.IndexSpec(primitive),
        replace(robin.ops, scores=ConvertedScores(_score, _score))).kernel
    sample = bind_boundary_sample(bvh.IndexSpec(primitive))
    assert sample is bind_boundary_sample(bvh.IndexSpec(primitive), primitive.measure.specialize(FP32),
                                          sample.region, block_dim=256)


@wp.func
def _score(value: float):
    return value


def test_robin_caches_custom_metric_binding():
    @dataclass(frozen=True)
    class CustomMetric:
        native = None

        def bind_robin(self, primitive, arithmetic: Arithmetic):
            @wp.func
            def valid(point: wp.vec2):
                return wp.isfinite(point)

            return replace(Euclidean().bind_robin(primitive, arithmetic), valid=valid)

    spec = bvh.IndexSpec(Segments2())

    def bind():
        return bind_robin_radius(spec, metric=CustomMetric())

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(bind)
        second = executor.submit(bind)
        query = first.result()
        assert query is second.result()
    assert query is bind_robin_radius(spec, policy=query.ops)


def test_silhouette_resolved_defaults():
    primitive = Segments2()
    query = bind_silhouette(bvh.IndexSpec(primitive))
    assert query is bind_silhouette(bvh.IndexSpec(primitive), Euclidean(), features=primitive.silhouette_features,
                                       stack_capacity=64, block_dim=64)
    assert query is not bind_silhouette(bvh.IndexSpec(primitive), block_dim=128)
    assert bind_star_radius(bvh.IndexSpec(primitive)) is bind_star_radius(bvh.IndexSpec(primitive), features=primitive.silhouette_features)


@pytest.mark.parametrize("bind", [queries.nearest.bind, queries.radius.bind,
                                  lambda spec, *args: queries.knn.bind(spec, 3, *args)])
@pytest.mark.parametrize("primitive", [Segments2(), Segments3(), Triangles3()])
def test_score_queries_normalize_equivalent_metric_records(bind, primitive):
    spec = bvh.IndexSpec(primitive)
    assert bind(spec) is bind(spec, Euclidean.with_ops(primitive.euclidean.specialize(FP32)))
    if isinstance(primitive, (Segments2, Segments3)):
        assert bind(spec, Angular()) is bind(spec, Angular.with_endpoints(primitive.endpoints))



def test_silhouette_reuses_bound_metric_across_feature_builders():
    primitive = Segments2()
    spec = bvh.IndexSpec(primitive)
    features = primitive.silhouette_features

    def build(*args, **kwargs):
        return features.build(*args, **kwargs)

    first = bind_silhouette(spec, features=features)
    second = bind_silhouette(spec, features=replace(features, build=build))
    assert second is not first
    assert second.query is first.query

def test_silhouette_normalizes_feature_metric_and_predicate_records():
    primitive = Triangles3()
    features = primitive.silhouette_features
    feature = features.feature_spec.primitive
    spec = bvh.IndexSpec(primitive)
    metric = Euclidean.with_ops(feature.euclidean.specialize(FP32))
    predicate = Silhouette.with_adjacent_normals(feature.adjacent_normals)
    assert bind_silhouette(spec) is bind_silhouette(spec, metric, features=features)
    assert bind_silhouette(spec) is not bind_silhouette(spec, metric, predicate=predicate)
    assert bind_silhouette(spec, Angular()) is bind_silhouette(
        spec, Angular.with_endpoints(feature.endpoints),
    )
    edges = SilhouetteEdges3()
    spec = bvh.IndexSpec(edges)
    assert queries.nearest.bind(spec, predicate=Silhouette()) is queries.nearest.bind(
        spec, predicate=Silhouette.with_adjacent_normals(edges.adjacent_normals),
    )
