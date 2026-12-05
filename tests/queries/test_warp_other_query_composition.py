"""Host-resolved query stages retain the public CPU result contract."""

from sengi.util.precision import Arithmetic
from sengi import bvh
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from dataclasses import replace

from sengi.bvh.device_tree import STACK_CAPACITY
from sengi.metrics.nearest import Angular, Euclidean
from sengi.primitives.points import Points2, Points3
from sengi.primitives.segments import Segments2
from sengi.primitives.triangles import Triangles3
from sengi.queries.classification import bind as bind_classification
from sengi.queries.domain import RayIteratorOps
from sengi.queries.knn import bind as bind_knn
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.overlap import bind as bind_overlap
from sengi.queries.radius import bind as bind_radius
from sengi.queries.rays import bind as bind_rays
from sengi.queries.region import bind as bind_region
from sengi.queries.region_classify import bind as bind_region_classify
from sengi.queries.robin_radius import bind as bind_robin
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.warp.contracts import TraversalHints, resolve_traversal_hints, warp_struct
from sengi.warp.launch import struct_arguments
from tests.typing.warp_api.query_extension import Cursor, next_hit
from tests.typing.warp_api.real_extension import ExternalArrays, ExternalPoints, builtin_evaluate, external_bound


def test_ray_stage_selection_and_canonical_identity():
    primitive = ExternalPoints()
    stateful = RayIteratorOps(state_type=Cursor, next_hit=next_hit)
    all_hits = bind_rays(bvh.IndexSpec(primitive), "all", ops=stateful)
    assert all_hits is bind_rays(bvh.IndexSpec(primitive), "all", ops=stateful)
    assert all_hits.describe()["components"] == {
        "arithmetic": "fp32",        "mode": "all", "ray_box": "interval", "scheduling": "flat",
        "hit_evaluation": "stateful", "output": "times_and_faces",
    }
    assert bind_rays(bvh.IndexSpec(Segments2()), "any").describe()["components"] == {
        "arithmetic": "fp32",        "mode": "any", "ray_box": "interval", "scheduling": "flat",
        "hit_evaluation": "single", "output": "count_and_status",
    }
    first_3d = bind_rays(bvh.IndexSpec(primitive), "first", ops=stateful)
    first_2d = bind_rays(bvh.IndexSpec(Segments2()), "first")
    assert first_3d.describe()["components"]["ray_box"] == "forward_inverse"
    assert first_2d.describe()["components"]["ray_box"] == "interval"


@pytest.mark.parametrize("mode", ["first", "any", "count", "all"])
def test_ray_group_leaves_override(mode):
    primitive = Triangles3()
    data = primitive.indexed([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], [[0, 1, 2]])
    index = bvh.build(primitive, data)
    flat = bind_rays(index.spec, mode, group_leaves=False)
    grouped = bind_rays(index.spec, mode, group_leaves=True)
    assert flat is not grouped
    assert flat.describe()["components"]["scheduling"] == "flat"
    assert grouped.describe()["components"]["scheduling"] == "grouped"
    assert grouped is bind_rays(index.spec, mode, group_leaves=np.bool_(True))
    assert flat is bind_rays(index.spec, mode, group_leaves=np.bool_(False))
    assert bind_rays(index.spec, mode) is (grouped if mode == "first" else flat)
    args = (index.data, np.array([.25, .25, 1.]), np.array([0., 0., -1.]))
    kwargs = {"max_hits": 2} if mode == "all" else {}
    for flat_result, grouped_result in zip(flat(*args, **kwargs), grouped(*args, **kwargs), strict=True):
        np.testing.assert_array_equal(grouped_result, flat_result)


def test_traversal_hint_record_validation():
    assert resolve_traversal_hints(ExternalPoints()) == TraversalHints()

    class InvalidHints(ExternalPoints):
        traversal_hints = None

    with pytest.raises(TypeError, match="traversal_hints must be a TraversalHints record"):
        bind_rays(bvh.IndexSpec(InvalidHints()), ops=RayIteratorOps(state_type=Cursor, next_hit=next_hit))


@pytest.mark.parametrize("bind,args,cache_bounds", [
    (bind_nearest, (), True), (bind_knn, (3,), True), (bind_radius, (), False),
])
@pytest.mark.parametrize("dimension", [2, 3])
def test_bound_metric_traversal_defaults_and_overrides(bind, args, cache_bounds, dimension):
    spec = bvh.IndexSpec((Points2() if dimension == 2 else Points3()))
    for metric, grouped in ((Angular(), False), (Euclidean(), True)):
        default = bind(spec, *args, metric=metric)
        assert default is bind(spec, *args, metric=metric, group_leaves=grouped, cache_bounds=cache_bounds)
        components = default.describe()["components"]
        assert components["scheduling"] == ("grouped" if grouped else "flat")
        assert components["deferred"] == ("cached_bound" if cache_bounds else "recomputed_bound")
        override = bind(spec, *args, metric=metric, group_leaves=not grouped, cache_bounds=not cache_bounds)
        components = override.describe()["components"]
        assert components["scheduling"] == ("flat" if grouped else "grouped")
        assert components["deferred"] == ("recomputed_bound" if cache_bounds else "cached_bound")


def test_angular_triangle_silhouette_traversal():
    spec = bvh.IndexSpec(Triangles3())
    with pytest.raises(TypeError, match="EndpointOps"):
        bind_nearest(spec, Angular())
    components = bind_silhouette(spec, Angular()).describe()["components"]
    assert components["scheduling"] == "flat"
    assert components["deferred"] == "recomputed_bound"


def test_callback_metric_retains_primitive_traversal_hints():
    class PointHints(Points3):
        traversal_hints = TraversalHints(True, frozenset())

    primitive = PointHints()
    query = bind_nearest(bvh.IndexSpec(primitive), evaluate=builtin_evaluate, lower_bound=external_bound)
    assert query.ops.traversal_hints == primitive.traversal_hints
    components = query.describe()["components"]
    assert components["scheduling"] == "grouped"
    assert components["deferred"] == "recomputed_bound"


def test_metric_bind_rejects_invalid_traversal_hints():
    class InvalidHints:
        native = None

        def bind(self, primitive, arithmetic: Arithmetic):
            return replace(Euclidean().bind(primitive, arithmetic), traversal_hints=None)

    with pytest.raises(TypeError, match="MetricOps.traversal_hints must be a TraversalHints record"):
        bind_nearest(bvh.IndexSpec(Points3()), InvalidHints())


def test_traversal_hints_validate_fields():
    with pytest.raises(TypeError, match="grouped_leaves must be a bool"):
        TraversalHints(grouped_leaves="false")
    with pytest.raises(TypeError, match="cached_bounds_for must be a frozenset"):
        TraversalHints(cached_bounds_for={"nearest"})
    with pytest.raises(ValueError, match="must name score query families"):
        TraversalHints(cached_bounds_for=frozenset(("closest",)))


@pytest.mark.parametrize("bind,args,deferred", [
    (bind_nearest, (), "recomputed_bound"), (bind_knn, (3,), "cached_bound"),
    (bind_radius, (), "recomputed_bound"),
])
def test_triangle_euclidean_traversal_defaults(bind, args, deferred):
    components = bind(bvh.IndexSpec(Triangles3()), *args, metric=Euclidean()).describe()["components"]
    assert components["scheduling"] == "grouped"
    assert components["deferred"] == deferred


def test_uncached_metric_binds_once_under_concurrent_first_binds():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    calls = []
    barrier = Barrier(4)

    class FreshMetric:
        native = None

        def bind(self, primitive, arithmetic: Arithmetic):
            calls.append(primitive)
            ops = Euclidean().bind(primitive, arithmetic)

            @wp.func
            def fresh_score(value: float):
                return value * value

            return replace(ops, to_score=fresh_score)

    metric = FreshMetric()
    spec = bvh.IndexSpec(Points3())

    def bind_once(_):
        barrier.wait()
        return bind_nearest(spec, metric)

    with ThreadPoolExecutor(4) as pool:
        queries = list(pool.map(bind_once, range(4)))
    assert len(calls) == 1
    assert all(query is queries[0] for query in queries)
    assert queries[0] is bind_nearest(spec, metric, group_leaves=True, cache_bounds=True)


def test_stateful_all_capacity_and_exclusion():
    primitive = ExternalPoints()
    index = bvh.build(primitive, ExternalArrays(jnp.array([[0., 0., 0.]])))
    query = jax.jit(bind_rays(index.spec, "all", ops=RayIteratorOps(state_type=Cursor, next_hit=next_hit)),
                    static_argnames=("max_hits",))
    origin, direction = jnp.array([[-1., 0., 0.]]), jnp.array([[1., 0., 0.]])
    times, faces, count, status = query(index.data, origin, direction, max_hits=1)
    np.testing.assert_array_equal(times, [[1.]])
    np.testing.assert_array_equal(faces, [[0]])
    np.testing.assert_array_equal(count, [2])
    np.testing.assert_array_equal(status, [-2])
    excluded = jax.jit(bind_rays(index.spec, "all", ops=RayIteratorOps(state_type=Cursor, next_hit=next_hit), exclude=True),
                       static_argnames=("max_hits",))
    times, faces, count, status = excluded(index.data, origin, direction, exclude_face=0, max_hits=1)
    np.testing.assert_array_equal(faces, [[-1]])
    np.testing.assert_array_equal(count, [0])
    np.testing.assert_array_equal(status, [0])


def test_small_query_composition_descriptions():
    primitive = Segments2()
    spec = bvh.IndexSpec(primitive)
    overlap = bind_overlap(spec)
    assert overlap.describe()["primitive"] == type(primitive).__name__
    assert overlap.describe()["components"] == {
        "arithmetic": "fp32",        "intersection": "primitive_aabb", "scheduling": "flat",
    }
    assert bind_region(spec).describe()["components"]["scheduling"] == "grouped"
    assert bind_region_classify(spec).describe()["components"]["region_scheduling"] == "grouped"
    assert overlap is bind_overlap(spec, block_dim=256, stack_capacity=STACK_CAPACITY)
    assert overlap is bind_overlap(spec, stack_capacity=STACK_CAPACITY, block_dim=256)
    assert overlap is not bind_overlap(spec, block_dim=128)
    assert bind_classification(bvh.IndexSpec(primitive)).describe()["components"] == {"event": "policy", "arithmetic": "fp32"}


def test_native_header_provider_validates_declarations():
    class InvalidNative(ExternalPoints):
        native = "quad.h"

    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        bind_overlap(bvh.IndexSpec(InvalidNative()))


def test_bind_rejects_misspelled_native_provider():
    class MisspelledNative:
        naitve = None
        space = ExternalPoints.space
        data_type = ExternalPoints.data_type
        load = ExternalPoints.load
        bounds_of_item = ExternalPoints.bounds_of_item

    with pytest.raises(TypeError, match="MisspelledNative must declare a native attribute"):
        bind_overlap(bvh.IndexSpec(MisspelledNative()))


@pytest.mark.parametrize("bind", [bind_nearest, bind_silhouette])
def test_metric_bind_requires_metric_ops(bind):
    class InvalidOperations:
        native = None

        def bind(self, primitive, arithmetic: Arithmetic):
            return object()

    with pytest.raises(TypeError, match="Metric.bind must return MetricOps"):
        bind(bvh.IndexSpec(Segments2()), InvalidOperations())


def test_silhouette_validates_metric_before_binding():
    class InvalidMetric:
        native = None
        bind = 1

    spec = bvh.IndexSpec(Segments2())
    for metric in (object(), InvalidMetric()):
        with pytest.raises(TypeError, match="silhouette.bind metric must implement Metric.bind"):
            bind_silhouette(spec, metric=metric)


def test_struct_arguments_requires_decorated_array_payload():
    class StructLookalike:
        vars = ExternalPoints.data_type.vars
        ctype = ExternalPoints.data_type.ctype

    @warp_struct
    class ScalarPayload:
        count: int

    @wp.struct
    class UnregisteredPayload:
        points: wp.array(dtype=wp.vec3)

    for payload in (StructLookalike, UnregisteredPayload):
        with pytest.raises(TypeError, match=r"sengi\.warp\.contracts\.warp_struct"):
            struct_arguments("geometry", payload)
    with pytest.raises(TypeError, match="payload struct fields must be Warp arrays"):
        struct_arguments("geometry", ScalarPayload)


def test_robin_policy_validation():
    class InvalidPolicy:
        native = None
        bind = 1

    class InvalidOperations:
        native = None

        def bind_robin(self, primitive, arithmetic: Arithmetic):
            return object()

    spec = bvh.IndexSpec(Segments2())
    with pytest.raises(TypeError, match="Robin radius requires a RobinOps record"):
        bind_robin(spec, InvalidPolicy())
    with pytest.raises(TypeError, match="requires a RobinOps record"):
        bind_robin(spec, metric=InvalidOperations())


@pytest.mark.parametrize("field", ["core_type", "feature_type"])
def test_robin_metadata_requires_decorated_structs(field):
    from sengi.boundary.data import BoundaryCore, SilhouetteMeta

    schema = BoundaryCore if field == "core_type" else SilhouetteMeta

    class StructLookalike:
        vars = schema.vars
        ctype = schema.ctype

    spec = bvh.IndexSpec(Segments2())
    ops = bind_robin(spec).ops
    for invalid in (StructLookalike, False):
        with pytest.raises(TypeError, match="Robin core and feature types must be decorated Warp structs"):
            bind_robin(spec, replace(ops, **{field: invalid}))
