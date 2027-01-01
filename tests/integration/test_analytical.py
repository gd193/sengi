"""Layer-1 analytical fixtures.

Hand-computed scenarios with closed-form expected answers. Run before
oracle/brute-force tests as a smoke layer — if these fail, the
framework itself is broken.

Each test parametrizes over the SAH and LBVH builders.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
import trimesh

from sengi import bvh, queries
from sengi.metrics.nearest import Euclidean
from tests.support._harness import (
    DIST_ATOL,
    DIST_RTOL,
    build_index,
    parametrize_builders,
)

# =====================================================================
# Single-triangle fixtures with closed-form answers.
# =====================================================================


@pytest.fixture(scope="module")
def single_triangle() -> trimesh.Trimesh:
    """One triangle in z=0: vertices (0,0,0), (1,0,0), (0,1,0)."""
    v = jnp.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=jnp.float32)
    f = jnp.asarray([[0, 1, 2]], dtype=jnp.int32)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


@parametrize_builders
def test_closest_point_above_centroid_bvh(single_triangle, builder):
    """Query at (1/3, 1/3, 2): closest is (1/3, 1/3, 0), dist = 2."""
    index = build_index(builder, single_triangle)
    x = jnp.asarray([1.0 / 3.0, 1.0 / 3.0, 2.0], dtype=jnp.float32)
    cp, dist, prim_idx, _ = queries.nearest.bind(index.spec, Euclidean())(index.data, x)
    assert int(prim_idx) == 0
    np.testing.assert_allclose(
        np.asarray(cp),
        np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]),
        rtol=DIST_RTOL,
        atol=DIST_ATOL,
    )
    np.testing.assert_allclose(float(dist), 2.0, rtol=DIST_RTOL, atol=DIST_ATOL)


@parametrize_builders
def test_first_hit_axis_ray_bvh(single_triangle, builder):
    """Ray from (0.25, 0.25, 5) heading in -z direction hits the
    triangle at t = 5.
    """
    index = build_index(builder, single_triangle)
    ro = jnp.asarray([0.25, 0.25, 5.0], dtype=jnp.float32)
    rd = jnp.asarray([0.0, 0.0, -1.0], dtype=jnp.float32)
    t_max = jnp.float32(100.0)
    t, prim_idx, hit, _ = queries.rays.bind(index.spec, "first")(
        index.data, ro, rd, t_max
    )
    assert bool(hit)
    assert int(prim_idx) == 0
    np.testing.assert_allclose(float(t), 5.0, rtol=DIST_RTOL, atol=DIST_ATOL)


@parametrize_builders
def test_aabb_overlap_known_bvh(single_triangle, builder):
    """AABB [(-0.1, -0.1, -0.1), (0.6, 0.6, 0.1)] clearly overlaps the
    triangle. AABB [(2, 2, 2), (3, 3, 3)] clearly does not.
    """
    index = build_index(builder, single_triangle)

    lo_in = jnp.asarray([-0.1, -0.1, -0.1], dtype=jnp.float32)
    hi_in = jnp.asarray([0.6, 0.6, 0.1], dtype=jnp.float32)
    overlap = queries.overlap.bind(index.spec)
    assert bool(overlap(index.data, lo_in, hi_in)[0])

    lo_out = jnp.asarray([2.0, 2.0, 2.0], dtype=jnp.float32)
    hi_out = jnp.asarray([3.0, 3.0, 3.0], dtype=jnp.float32)
    assert not bool(overlap(index.data, lo_out, hi_out)[0])


def test_invalid_cgal_include_dir_stops_discovery(tmp_path, monkeypatch):
    from tests.support import _cgal

    monkeypatch.setenv("CGAL_INCLUDE_DIR", str(tmp_path))
    _cgal.executable.cache_clear()
    with pytest.raises(RuntimeError, match="CGAL_INCLUDE_DIR"):
        _cgal.executable()


def test_exact_closed_cap_ties_and_reference_cache(
    single_triangle, tmp_path, monkeypatch
):
    from tests.support import _cgal

    faces = np.repeat(single_triangle.faces, 2, axis=0)
    inputs = {"points": np.float32([[0.25, 0.25, 1]]), "radii": np.float32([1])}

    def reference(mode):
        return _cgal.reference(
            single_triangle.vertices, faces, mode, inputs, cache=tmp_path
        )

    tied = reference("nearest")
    assert sorted(tied[0]) == [[i, 1, 0, 0.25, 0.25, 0] for i in range(2)]
    assert reference("ball")[0][0] == [2, 3]
    inputs["radii"][0] = 0.5
    assert reference("nearest") == [[]]
    inputs["radii"][0] = 1
    monkeypatch.setattr(
        _cgal.subprocess, "run", lambda *a, **k: pytest.fail("cache miss")
    )
    assert reference("nearest") == tied
    for path in tmp_path.glob("*.json"):
        path.write_text("{}")
    with pytest.raises(ValueError, match="corrupt"):
        reference("nearest")


def test_exact_shared_edge_and_closed_parameter():
    from tests.support._cgal import reference

    vertices = np.float32([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    faces = np.int32([[0, 1, 2], [2, 3, 0]])
    inputs = {
        "origins": np.float32([[0.5, 0.5, 0]]),
        "directions": np.float32([[0, 0, 2]]),
        "min_t": np.float32([0.5]),
        "max_t": np.float32([0.5]),
    }
    assert len(reference(vertices, faces, "ray", inputs)[0]) == 2
    hits = reference(vertices, faces, "ray", inputs, half_open=True)[0]
    assert len(hits) == 1 and hits[0][1:] == [0.5, 1, 1]
    inputs["excluded"] = np.int32([hits[0][0]])
    assert reference(vertices, faces, "ray", inputs, half_open=True) == [[]]


@pytest.mark.parametrize("query", ["count_hits", "radius_count"])
def test_precision_witness_cannot_hide_separated_errors(query):
    from tests.correctness import contacts
    from tests.support._geometry_checks import answers, assess, verdict

    ((geo, ((case, inputs),)),) = contacts([query])
    rows = answers(geo, case, inputs)
    exact, alternate = (2, 0) if query == "count_hits" else (0, 2)
    assert verdict(query, {"value": exact}, rows[0], "cfp32") == "pass"
    assert verdict(query, {"value": alternate}, rows[0], "fp32") == "ambiguous"
    assert verdict(query, {"value": alternate}, rows[0], "cfp32") == "fail"
    assert verdict(query, {"value": 1}, rows[0], "fp32") == "fail"
    for row, correct in zip(rows[1:], [0, 2], strict=True):
        assert verdict(query, {"value": correct}, row, "fp32") == "pass"
        assert verdict(query, {"value": 2 - correct}, row, "fp32") == "fail"
    invalid = {"status": np.int32([-1, 0, 1]), "value": np.int32([alternate, 0, 2])}
    assert assess(geo, case, inputs, invalid, rows, "fp32")[0] == ["fail"]
    if query == "radius_count":
        # A strict cutoff would accidentally return the exact geometric result.
        strict = {"status": np.int32([0, 0, 1]), "value": np.int32([0, 0, 2])}
        assert assess(geo, case, inputs, strict, rows, "fp32", np.array([2, 0, 2]))[
            0
        ] == ["fail"]


def test_nearest_score_tie_still_requires_the_named_projection():
    from benchmarks.assets import Geometry
    from benchmarks.cases import Case
    from tests.support._geometry_checks import answers, assess

    # Squared distances 1 and 1 + 2^-26 round to the same binary32 score.
    h = 2.0**-13
    geometry = Geometry(
        "pair",
        "tiny",
        "triangles",
        {
            "vertices": np.float32(
                [[0, 0, 1], [1, 0, 1], [0, 1, 1], [h, 0, 1], [1, 0, 1], [h, 1, 1]]
            ),
            "faces": np.int32([[0, 1, 2], [3, 4, 5]]),
        },
    )
    case = Case("closest_point", "pair", "tiny", batch_size=1)
    x = {"points": np.zeros((1, 3), np.float32), "radii": np.float32([np.inf])}
    out = {
        "point": np.float32([[h, 0, 1]]),
        "id": np.int32([1]),
        "status": np.int32([1]),
        "distance": np.float32([1]),
    }
    expected = answers(geometry, case, x)
    assert assess(geometry, case, x, out, expected, "fp32")[0] == ["ambiguous"]
    out["point"][0, 0] = 0
    assert assess(geometry, case, x, out, expected, "fp32")[0] == ["fail"]
    assert assess(geometry, case, x, out, [], "fp32")[0] == ["unverified"]


def test_nearest_rounding_reversal():
    from benchmarks.assets import Geometry
    from benchmarks.cases import Case
    from tests.support._geometry_checks import answers, assess, score_evidence
    from tests.support._warp_helpers import TRIANGLES

    # A is geometrically closer. The fused FP32 sum can rank B first.
    a, b = np.float32(
        [[0.60000014, 0.49999988, 0.61999995], [0.60000008, 0.50000006, 0.61999989]]
    )
    offsets = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    geo = Geometry(
        "pair",
        "tiny",
        "triangles",
        {
            "vertices": np.vstack([a + offsets, b + offsets]),
            "faces": np.int32([[0, 1, 2], [3, 4, 5]]),
        },
    )
    x = {"points": np.zeros((1, 3), np.float32), "radii": np.float32([np.inf])}
    knn = Case("knn", "pair", "tiny", batch_size=1, parameters={"k": 1})
    query = queries.knn.bind(bvh.IndexSpec(TRIANGLES), 1, Euclidean())
    scores, distances = score_evidence(geo, knn, x, {"id": np.int32([[0, 1]])}, query)
    assert scores[0, 1] < scores[0, 0]
    out = {
        "id": np.int32([[1]]),
        "status": np.int32([1]),
        "count": np.int32([1]),
        "distance": distances[:, 1:],
    }
    evidence = scores[:, 1:], distances[:, 1:]
    expected = answers(geo, knn, x)
    assert expected[0][0][0] == 0
    assert assess(geo, knn, x, out, expected, "fp32", evidence)[0] == ["ambiguous"]
    nearest = Case("closest_point", "pair", "tiny", batch_size=1)
    winner = {
        "point": b[None],
        "id": np.int32([1]),
        "status": np.int32([1]),
        "distance": distances[:, 1],
    }
    assert assess(geo, nearest, x, winner, expected, "fp32")[0] == ["ambiguous"]


def test_first_hit_requires_earliest_device_time():
    from benchmarks.assets import Geometry
    from benchmarks.cases import Case
    from tests.support._geometry_checks import answers, assess
    from tests.support._warp_helpers import TRIANGLES

    # Translating by the origin rounds the first two depths to 2, although
    # their exact times round to distinct floats. The third stays later.
    tri = np.float32([[0, 0, 1], [1, 0, 1], [0, 1, 1]])
    vertices = np.vstack([tri + np.float32([0, 0, dz]) for dz in (0, 2**-23, 2**-15)])
    faces = np.arange(9, dtype=np.int32).reshape(-1, 3)
    geo = Geometry("pair", "tiny", "triangles", {"vertices": vertices, "faces": faces})
    case = Case("first_hit", "pair", "tiny", batch_size=1)
    x = {
        "origins": np.float32([[0.25, 0.25, -1]]),
        "directions": np.float32([[0, 0, 5]]),
        "min_t": np.float32([0]),
        "max_t": np.float32([1]),
    }
    expected = answers(geo, case, x)
    assert np.float32(expected[0][0][1]) < np.float32(expected[0][1][1])
    for face, decision in [(1, "ambiguous"), (2, "fail")]:
        index = bvh.build(
            TRIANGLES, TRIANGLES.indexed(vertices, faces[face : face + 1])
        )
        t, _, hit, status = queries.rays.bind(index.spec, "first")(
            index.data, x["origins"], x["directions"], x["max_t"]
        )
        out = {
            "id": np.int32([face]),
            "distance": np.asarray(t),
            "hit": np.asarray(hit),
            "status": np.asarray(status),
        }
        assert assess(geo, case, x, out, expected, "fp32")[0] == [decision]


def test_knn_cutoff_ties_cannot_displace_a_closer_face():
    from benchmarks.assets import Geometry
    from benchmarks.cases import Case
    from tests.support._geometry_checks import answers, assess, score_evidence
    from tests.support._warp_helpers import TRIANGLES

    # All three distances fit the output tolerance but only the last two tie.
    tri = np.float32([[0, 0, 1], [1, 0, 1], [0, 1, 1]])
    farther = tri + np.float32([0, 0, 2**-16])
    geo = Geometry(
        "ties",
        "tiny",
        "triangles",
        {
            "vertices": np.vstack([tri, farther]),
            "faces": np.int32([[0, 1, 2], [3, 4, 5], [3, 4, 5]]),
        },
    )
    case = Case("knn", "ties", "tiny", batch_size=1, parameters={"k": 2})
    x = {"points": np.zeros((1, 3), np.float32), "radii": np.float32([np.inf])}
    expected = answers(geo, case, x)
    query = queries.knn.bind(bvh.IndexSpec(TRIANGLES), 2, Euclidean())
    for first, decision in [(0, "pass"), (1, "fail")]:
        out = {
            "id": np.int32([[first, 2]]),
            "count": np.int32([2]),
            "status": np.int32([1]),
        }
        evidence = score_evidence(geo, case, x, out, query)
        out["distance"] = evidence[1]
        assert assess(geo, case, x, out, expected, "fp32", evidence)[0] == [decision]


def test_cgal_classification_and_region_contacts():
    from tests.support._cgal import reference

    cube = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    points = np.float32([[0, 0, 0], [1, 1, 1], [2, 0, 0]])
    assert reference(cube.vertices, cube.faces, "classify", {"points": points}) == [
        -1,
        0,
        1,
    ]
    result = reference(
        cube.vertices, cube.faces, "box", {"lower": points, "upper": points + 0.1}
    )
    assert [row[2] for row in result] == [1, 0, -1]
    assert result[1][1] > 0
