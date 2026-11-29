"""Host-resolved query stages retain the public CPU result contract."""

from sengi import bvh
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from dataclasses import replace

from sengi.bvh.device_tree import STACK_CAPACITY
from sengi.primitives.segments import Segments
from sengi.primitives.triangles import Triangles
from sengi.queries.classification import bind as bind_classification
from sengi.queries.domain import RayOps
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.overlap import bind as bind_overlap
from sengi.queries.rays import bind as bind_rays
from sengi.queries.robin_radius import bind as bind_robin
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.warp.contracts import TraversalHints, resolve_traversal_hints
from sengi.warp.launch import struct_arguments
from tests.typing.warp_api.query_extension import Cursor, next_hit
from tests.typing.warp_api.real_extension import ExternalArrays, ExternalPoints


def test_ray_stage_selection_and_canonical_identity():
    primitive = ExternalPoints()
    stateful = RayOps(state_type=Cursor, next_hit=next_hit)
    all_hits = bind_rays(bvh.IndexSpec(primitive), "all", ops=stateful)
    assert all_hits is bind_rays(bvh.IndexSpec(primitive), "all", ops=stateful)
    assert all_hits.describe()["components"] == {
        "mode": "all", "ray_box": "interval", "scheduling": "flat",
        "hit_evaluation": "stateful", "output": "times_and_faces",
    }
    assert bind_rays(bvh.IndexSpec(Segments(2)), "any").describe()["components"] == {
        "mode": "any", "ray_box": "interval", "scheduling": "flat",
        "hit_evaluation": "single", "output": "count_and_status",
    }
    first_3d = bind_rays(bvh.IndexSpec(primitive), "first", ops=stateful)
    first_2d = bind_rays(bvh.IndexSpec(Segments(2)), "first")
    assert first_3d.describe()["components"]["ray_box"] == "forward_inverse"
    assert first_2d.describe()["components"]["ray_box"] == "interval"


@pytest.mark.parametrize("mode", ["first", "any", "count", "all"])
def test_ray_group_leaves_override(mode):
    primitive = Triangles()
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
        bind_rays(bvh.IndexSpec(InvalidHints()), ops=RayOps(state_type=Cursor, next_hit=next_hit))


def test_stateful_all_capacity_and_exclusion():
    primitive = ExternalPoints()
    index = bvh.build(primitive, ExternalArrays(jnp.array([[0., 0., 0.]])))
    query = jax.jit(bind_rays(index.spec, "all", ops=RayOps(state_type=Cursor, next_hit=next_hit)),
                    static_argnames=("max_hits",))
    origin, direction = jnp.array([[-1., 0., 0.]]), jnp.array([[1., 0., 0.]])
    times, faces, count, status = query(index.data, origin, direction, max_hits=1)
    np.testing.assert_array_equal(times, [[1.]])
    np.testing.assert_array_equal(faces, [[0]])
    np.testing.assert_array_equal(count, [2])
    np.testing.assert_array_equal(status, [-2])
    excluded = jax.jit(bind_rays(index.spec, "all", ops=RayOps(state_type=Cursor, next_hit=next_hit), exclude=True),
                       static_argnames=("max_hits",))
    times, faces, count, status = excluded(index.data, origin, direction, exclude_face=0, max_hits=1)
    np.testing.assert_array_equal(faces, [[-1]])
    np.testing.assert_array_equal(count, [0])
    np.testing.assert_array_equal(status, [0])


def test_small_query_composition_descriptions():
    primitive = Segments(2)
    spec = bvh.IndexSpec(primitive)
    overlap = bind_overlap(spec)
    assert overlap.describe()["primitive"] == type(primitive).__name__
    assert overlap.describe()["components"] == {"intersection": "primitive_aabb"}
    assert overlap is bind_overlap(spec, block_dim=256, stack_capacity=STACK_CAPACITY)
    assert overlap is bind_overlap(spec, stack_capacity=STACK_CAPACITY, block_dim=256)
    assert overlap is not bind_overlap(spec, block_dim=128)
    assert bind_classification(bvh.IndexSpec(primitive)).describe()["components"] == {"event": "policy"}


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

        def bind(self, primitive):
            return object()

    with pytest.raises(TypeError, match="Metric.bind must return MetricOps"):
        bind(bvh.IndexSpec(Segments(2)), InvalidOperations())


def test_silhouette_validates_metric_before_binding():
    class InvalidMetric:
        native = None
        bind = 1

    spec = bvh.IndexSpec(Segments(2))
    for metric in (object(), InvalidMetric()):
        with pytest.raises(TypeError, match="silhouette.bind metric must implement Metric.bind"):
            bind_silhouette(spec, metric=metric)


def test_struct_arguments_requires_decorated_array_payload():
    class StructLookalike:
        vars = ExternalPoints.data_type.vars
        ctype = ExternalPoints.data_type.ctype

    @wp.struct
    class ScalarPayload:
        count: int

    with pytest.raises(TypeError, match="geometry payload type must be a decorated Warp struct"):
        struct_arguments("geometry", StructLookalike)
    with pytest.raises(TypeError, match="payload struct fields must be Warp arrays"):
        struct_arguments("geometry", ScalarPayload)


def test_robin_policy_validation():
    class InvalidPolicy:
        native = None
        bind = 1

    class InvalidOperations:
        native = None

        def bind(self, primitive, metric):
            return object()

    spec = bvh.IndexSpec(Segments(2))
    with pytest.raises(TypeError, match="policy must be RobinOps or implement RobinPolicy.bind"):
        bind_robin(spec, InvalidPolicy())
    with pytest.raises(TypeError, match="must return RobinOps"):
        bind_robin(spec, InvalidOperations())


@pytest.mark.parametrize("field", ["core_type", "feature_type"])
def test_robin_metadata_requires_decorated_structs(field):
    from sengi.boundary.data import BoundaryCore, SilhouetteMeta

    schema = BoundaryCore if field == "core_type" else SilhouetteMeta

    class StructLookalike:
        vars = schema.vars
        ctype = schema.ctype

    spec = bvh.IndexSpec(Segments(2))
    ops = bind_robin(spec).ops
    for invalid in (StructLookalike, False):
        with pytest.raises(TypeError, match="Robin core and feature types must be decorated Warp structs"):
            bind_robin(spec, replace(ops, **{field: invalid}))
