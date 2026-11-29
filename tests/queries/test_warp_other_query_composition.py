"""Host-resolved query stages retain the public CPU result contract."""

from sengi import bvh
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sengi.queries.domain import RayOps
from sengi.primitives.segments import Segments
from sengi.queries.classification import bind as bind_classification
from sengi.queries.overlap import bind as bind_overlap
from sengi.queries.rays import bind as bind_rays
from sengi.primitives.triangles import Triangles
from sengi.warp.contracts import TraversalHints, resolve_traversal_hints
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
    assert bind_overlap(bvh.IndexSpec(primitive)).describe()["components"] == {"intersection": "primitive_aabb"}
    assert bind_classification(bvh.IndexSpec(primitive)).describe()["components"] == {"event": "policy"}
