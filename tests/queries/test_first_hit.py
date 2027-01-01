"""First hit against CGAL and exhaustive references."""

from __future__ import annotations

import numpy as np

from sengi import queries
from tests.support._cgal import reference
from tests.support._harness import T_ATOL, T_RTOL, build_index, parametrize_builders
from tests.support._invariants import assert_first_hit_consistent
from tests.support._warp_helpers import _oracle_ray


@parametrize_builders
def test_first_hit_matches_cgal_and_numpy(tri_fixture, builder):
    index = build_index(builder, tri_fixture.mesh)
    ros = tri_fixture.query_ray_origins
    rds = tri_fixture.query_ray_dirs
    mts = tri_fixture.query_ray_max_t

    t_t, idx_t, hit_t, _ = queries.rays.bind(index.spec, "first")(
        index.data, ros, rds, mts
    )

    mesh = tri_fixture.mesh
    vertices = np.asarray(mesh.vertices, np.float64)
    t_b = np.asarray(
        [
            _oracle_ray(vertices, mesh.faces, o, d, cap)[0]
            for o, d, cap in zip(
                np.asarray(ros, np.float64),
                np.asarray(rds, np.float64),
                np.asarray(mts),
            )
        ]
    )
    hit_b = np.isfinite(t_b)
    np.testing.assert_array_equal(
        np.asarray(hit_t),
        np.asarray(hit_b),
        err_msg="hit-mask disagrees with NumPy oracle",
    )
    mask = np.asarray(hit_t) & np.asarray(hit_b)
    if mask.any():
        np.testing.assert_allclose(
            np.asarray(t_t)[mask],
            np.asarray(t_b)[mask],
            rtol=T_RTOL,
            atol=T_ATOL,
            err_msg="t disagrees with NumPy oracle on common hits",
        )

    ros_np = np.asarray(ros)
    rds_np = np.asarray(rds)
    mts_np = np.asarray(mts)
    rows = reference(
        mesh.vertices,
        mesh.faces,
        "ray",
        {
            "origins": ros_np,
            "directions": rds_np,
            "max_t": mts_np,
            "min_t": np.zeros_like(mts_np),
        },
    )
    t_o = np.array(
        [min((t for _, t, exact, _ in row if exact), default=np.inf) for row in rows]
    )
    hit_o = np.isfinite(t_o)
    np.testing.assert_array_equal(
        np.asarray(hit_t), hit_o, err_msg="hit-mask disagrees with CGAL"
    )
    mask = np.asarray(hit_t) & hit_o
    if mask.any():
        np.testing.assert_allclose(
            np.asarray(t_t)[mask],
            t_o[mask],
            rtol=T_RTOL,
            atol=T_ATOL,
            err_msg="t disagrees with CGAL on common hits",
        )

    assert_first_hit_consistent(tri_fixture.mesh, ros, rds, mts, t_t, idx_t, hit_t)
