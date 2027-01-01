"""Closest point against CGAL and exhaustive references."""

from __future__ import annotations

import numpy as np

from sengi import queries
from sengi.metrics.nearest import Euclidean
from tests.support._cgal import reference
from tests.support._harness import (
    DIST_ATOL,
    DIST_RTOL,
    build_index,
    parametrize_builders,
)
from tests.support._invariants import assert_closest_point_consistent
from tests.support._warp_helpers import _oracle_closest


@parametrize_builders
def test_closest_point_matches_cgal_and_numpy(tri_fixture, builder):
    index = build_index(builder, tri_fixture.mesh)
    qs = tri_fixture.query_points
    cp_t, d_t, idx_t, _ = queries.nearest.bind(index.spec, Euclidean())(index.data, qs)

    mesh = tri_fixture.mesh
    d_b = [_oracle_closest(mesh.vertices, mesh.faces, q)[1] for q in np.asarray(qs)]
    np.testing.assert_allclose(
        np.asarray(d_t),
        d_b,
        rtol=DIST_RTOL,
        atol=DIST_ATOL,
        err_msg="distances disagree with NumPy oracle",
    )

    qs_np = np.asarray(qs)
    rows = reference(
        mesh.vertices,
        mesh.faces,
        "nearest",
        {
            "points": qs_np,
            "radii": np.full(len(qs_np), np.inf),
        },
    )
    d_o = [row[0][1] for row in rows]
    np.testing.assert_allclose(
        np.asarray(d_t),
        d_o,
        rtol=DIST_RTOL,
        atol=DIST_ATOL,
        err_msg="distances disagree with CGAL oracle",
    )

    assert_closest_point_consistent(tri_fixture.mesh, qs, cp_t, d_t, idx_t)
