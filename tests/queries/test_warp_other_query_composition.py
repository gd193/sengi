"""Host-resolved query stages retain the public CPU result contract."""

from sengi import bvh
import jax
import jax.numpy as jnp
import numpy as np

from sengi.queries.domain import RayOps
from sengi.primitives.segments import Segments
from sengi.queries.classification import bind as bind_classification
from sengi.queries.overlap import bind as bind_overlap
from sengi.queries.rays import bind as bind_rays
from tests.typing.warp_api.query_extension import Cursor, next_hit
from tests.typing.warp_api.real_extension import ExternalArrays, ExternalPoints


def test_ray_stage_selection_and_canonical_identity():
    primitive = ExternalPoints()
    stateful = RayOps(state_type=Cursor, next_hit=next_hit)
    all_hits = bind_rays(bvh.IndexSpec(primitive), "all", ops=stateful)
    assert all_hits is bind_rays(bvh.IndexSpec(primitive), "all", ops=stateful)
    assert all_hits.describe()["components"] == {
        "mode": "all", "ray_box": "interval", "hit_evaluation": "stateful", "output": "times_and_faces",
    }
    assert bind_rays(bvh.IndexSpec(Segments(2)), "any").describe()["components"] == {
        "mode": "any", "ray_box": "interval", "hit_evaluation": "single", "output": "count_and_status",
    }
    first_3d = bind_rays(bvh.IndexSpec(primitive), "first", ops=stateful)
    first_2d = bind_rays(bvh.IndexSpec(Segments(2)), "first")
    assert first_3d.describe()["components"]["ray_box"] == "forward_inverse"
    assert first_2d.describe()["components"]["ray_box"] == "interval"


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
