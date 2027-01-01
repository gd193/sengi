"""Semantic checks for the canonical triangle cases, independent of peer libraries."""

import math

import numpy as np

from benchmarks.queries.validation import validate
from benchmarks.workloads import RAY_MODES
from tests.support._cgal import reference
from tests.support._harness import DIST_ATOL, DIST_RTOL, T_ATOL, T_RTOL
from tests.support._warp_helpers import _closest_triangle


def answers(geometry, case, inputs):
    v, f = geometry.arrays["vertices"], geometry.arrays["faces"]
    q = case.query
    if q in RAY_MODES:
        return reference(v, f, "ray", inputs, half_open=q in ("count_hits", "all_hits"))
    if q.startswith("radius_"):
        return reference(v, f, "ball", inputs)
    if q in ("aabb_overlap", "region_count", "region_any", "classify_box"):
        return reference(v, f, "box", inputs)
    if q == "classify_point":
        return reference(v, f, "classify", inputs)
    if q in ("closest_point", "nearest_selected", "knn"):
        return reference(
            v, f, "nearest", inputs, k=case.parameters.get("k", 4) if q == "knn" else 1
        )
    if q in ("closest_silhouette", "star_radius", "robin_radius"):
        features = reference(v, f, "silhouette", inputs)
        if q == "closest_silhouette":
            return features
        if q == "robin_radius":
            if case.parameters.get("robin_coefficient", 1) != 1:
                raise ValueError("the analytic Robin case requires unit coefficient")
            limits = reference(v, f, "robin", inputs)
        else:
            limits = inputs["radii"]
        return [
            min(float(cap), row[0][1]) if row else float(cap)
            for row, cap in zip(features, limits, strict=True)
        ]
    if q == "sample_boundary":
        return None  # The distribution is checked as a batch.
    raise ValueError(f"missing oracle for {q}")


def _ray_matches(q, result, hits):
    if q == "any_hit":
        return result["value"] == bool(hits)
    if q == "count_hits":
        return result["value"] == len(hits)
    if q == "first_hit":
        if not hits:
            return result["status"] == 0
        face = result["id"]
        return (
            face in hits
            and np.float32(hits[face]) == np.float32(min(hits.values()))
            and math.isclose(
                result["distance"], hits[face], rel_tol=T_RTOL, abs_tol=T_ATOL
            )
        )
    if result["count"] != len(hits):
        return False
    return all(
        face in hits and math.isclose(t, hits[face], rel_tol=T_RTOL, abs_tol=T_ATOL)
        for face, t in zip(
            result["id"][: len(hits)], result["distance"][: len(hits)], strict=True
        )
    )


def _nearest_matches(q, result, candidates):
    if not candidates:
        return result["status"] == 0
    by_id = {face: (distance, point) for face, distance, _, *point in candidates}
    if q == "knn":
        count = min(len(candidates), len(result["id"]))
        if result["count"] != count:
            return False
        chosen = set(result["id"][:count])
        if any(face not in chosen for face, _, required, *_ in candidates if required):
            return False
        for rank, face in enumerate(result["id"][:count]):
            if face not in by_id:
                return False
            distance = by_id[face][0]
            if not (
                math.isclose(
                    distance, candidates[rank][1], rel_tol=DIST_RTOL, abs_tol=DIST_ATOL
                )
                and math.isclose(
                    result["distance"][rank],
                    distance,
                    rel_tol=DIST_RTOL,
                    abs_tol=DIST_ATOL,
                )
            ):
                return False
        return True
    if result["id"] not in by_id:
        return False
    distance, point = by_id[result["id"]]
    return math.isclose(
        result["distance"], distance, rel_tol=DIST_RTOL, abs_tol=DIST_ATOL
    ) and np.allclose(result["point"], point, rtol=DIST_RTOL, atol=DIST_ATOL)


def verdict(q, result, expected, arithmetic):
    """Classify a contract-valid row. Ambiguity needs a matching rounding witness."""
    if q in RAY_MODES:
        exact = {face: t for face, t, hit, _ in expected if hit}
        if _ray_matches(q, result, exact):
            return "pass"
        rounded = {face: t for face, t, _, hit in expected if hit}
        if (
            arithmetic == "fp32"
            and rounded != exact
            and _ray_matches(q, result, rounded)
        ):
            return "ambiguous"
        return "fail"
    if q.startswith("radius_"):

        def reduce(pair):
            count, weight = pair
            return {
                "radius_count": count,
                "radius_accumulate": weight,
                "radius_any": int(count > 0),
            }[q]

        if result["value"] == reduce(expected[0]):
            return "pass"
        if result["value"] == reduce(expected[1 if arithmetic == "fp32" else 2]):
            return "ambiguous"
        return "fail"
    if q in ("closest_point", "nearest_selected", "knn", "closest_silhouette"):
        ok = _nearest_matches(q, result, expected)
    elif q in ("star_radius", "robin_radius"):
        ok = math.isclose(result["distance"], expected, rel_tol=3e-5, abs_tol=3e-5)
    elif q == "classify_point":
        ok = result["value"] == expected
    elif q in ("region_count", "region_any", "aabb_overlap", "classify_box"):
        overlap, n, sign = expected
        ok = (
            result["value"]
            == {
                "region_count": n,
                "region_any": int(n > 0),
                "aabb_overlap": overlap,
                "classify_box": sign,
            }[q]
        )
    else:
        return "unverified"
    return "pass" if ok else "fail"


def sample_verdict(geometry, out):
    """Full surface draws have a known PDF and area-weighted first moment."""
    tri = geometry.arrays["vertices"][geometry.arrays["faces"]].astype(float)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normals, axis=1) * 0.5
    normals /= 2 * area[:, None]
    ids = out["id"]
    if not (
        np.all(out["status"] == 1)
        and np.allclose(out["pdf"], 1 / area.sum(), rtol=3e-5, atol=0)
        and np.allclose(out["normal"], normals[ids], rtol=3e-5, atol=3e-5)
    ):
        return "fail"
    points = out["point"].astype(float)
    projected = [_closest_triangle(p, tri[i]) for p, i in zip(points, ids, strict=True)]
    if not np.allclose(points, projected, rtol=DIST_RTOL, atol=DIST_ATOL):
        return "fail"
    if len(points) < 256:
        return "unverified"
    # Uniform barycentric coordinates have E[u_i^2]=1/6 and E[u_i u_j]=1/12.
    mean = np.average(tri.mean(axis=1), axis=0, weights=area)
    second = (np.square(tri.sum(axis=1)) + np.square(tri).sum(axis=1)) / 12
    variance = np.maximum(0, np.average(second, axis=0, weights=area) - mean**2)
    if (
        np.abs(points.mean(axis=0) - mean)
        > 6 * np.sqrt(variance / len(points)) + DIST_ATOL
    ).any():
        return "fail"
    return "pass"


def _computed_first(geometry, inputs, i, result, candidates, arithmetic):
    """Replay disputed hits one face at a time, independent of BVH ordering."""
    import jax
    import warp as wp

    from sengi import bvh, queries
    from sengi.util.precision import CFP32, FP32
    from tests.support._warp_helpers import TRIANGLES

    selected = result["id"]
    if result["status"] != 1:
        return False
    mode = FP32 if arithmetic == "fp32" else CFP32
    ray = queries.rays.bind(bvh.IndexSpec(TRIANGLES), "first", arithmetic=mode)
    times = {}
    # Test each admissible hit set separately. Never combine faces from
    # incompatible edge decisions to justify the reported winner.
    for column in (2, 3) if arithmetic == "fp32" else (2,):
        hits = {item[0]: item[1] for item in candidates if item[column]}
        if selected not in hits or not math.isclose(
            hits[selected], min(hits.values()), rel_tol=T_RTOL, abs_tol=T_ATOL
        ):
            continue
        with jax.default_device(wp.device_to_jax(wp.get_device())):
            for face in hits.keys() - times.keys():
                vertices = geometry.arrays["vertices"][geometry.arrays["faces"][face]]
                source = TRIANGLES.indexed(vertices, np.int32([[0, 1, 2]]))
                index = bvh.build(TRIANGLES, source)
                t, _, _, status = ray(
                    index.data,
                    inputs["origins"][i],
                    inputs["directions"][i],
                    inputs["max_t"][i],
                    min_t=inputs["min_t"][i],
                )
                times[face] = float(t) if int(status) == 1 else math.nan
        if times[selected] == result["distance"] and all(
            math.isclose(times[f], t, rel_tol=T_RTOL, abs_tol=T_ATOL)
            and times[selected] <= times[f]
            for f, t in hits.items()
        ):
            return True
    return False


def _computed_nearest(geometry, case, point, result, candidates, arithmetic):
    """Require a device tie or reversal and verify the selected CGAL projections."""
    import warp as wp

    from benchmarks.adapters.sengi import PRIMITIVES, bound_query
    from benchmarks.queries.witness import triangle_score_kernel, triangle_scores
    from sengi.bvh import IndexSpec
    from sengi.util.precision import CFP32, FP32

    if not candidates or result["status"] != 1:
        return False
    ids = np.atleast_1d(result["id"])
    actual = ids[ids >= 0]
    count = min(len(ids), len(candidates))
    if len(actual) != count:
        return False
    exact_ids = {item[0] for item in candidates}
    required = {item[0] for item in candidates if item[2]}
    if required <= set(actual) <= exact_ids:
        return False
    # Every selected face must score no worse than every omitted exact
    # candidate, including ties at the cutoff. Compare before conversion.
    primitive = PRIMITIVES["triangles"]
    query = bound_query(
        case, IndexSpec(primitive), arithmetic=FP32 if arithmetic == "fp32" else CFP32
    )
    ids = np.concatenate((actual, np.int32(sorted(exact_ids - set(actual)))))
    scores, distances = triangle_scores(
        triangle_score_kernel(query),
        primitive,
        geometry,
        np.tile(point, (len(ids), 1)),
        ids,
        wp.get_device(),
    )
    if not (
        np.isfinite(scores).all()
        and (scores >= 0).all()
        and scores[:count].max() <= scores[count:].min()
        and np.array_equal(distances[:count], np.atleast_1d(result["distance"])[:count])
    ):
        return False
    # Reindex locally so the witness cache is independent of unrelated geometry.
    triangles = geometry.arrays["vertices"][geometry.arrays["faces"][actual]]
    selected = reference(
        triangles.reshape(-1, 3),
        np.arange(3 * count).reshape(-1, 3),
        "nearest",
        {"points": point[None], "radii": np.array([np.inf])},
        k=count,
    )[0]
    for item in selected:
        item[0] = int(actual[item[0]])
    return _nearest_matches(case.query, result, selected) and all(
        math.isclose(a[1], b[1], rel_tol=DIST_RTOL, abs_tol=DIST_ATOL)
        for a, b in zip(selected, candidates[:count], strict=True)
    )


def assess(geometry, case, inputs, out, expected, arithmetic, evidence=None):
    if evidence is not None and case.query.startswith("radius_"):
        if not np.array_equal(evidence, out["value"]):
            return ["fail"], {
                "device cap": evidence.tolist(),
                "actual": out["value"].tolist(),
            }
        evidence = None
    status, detail = validate(
        case,
        geometry,
        inputs,
        out,
        sengi_arithmetic=arithmetic,
        score_evidence=evidence,
    )
    if status != "unchecked":
        return ["fail"], {"contract": detail}
    if case.query == "sample_boundary":
        return [sample_verdict(geometry, out)], {}
    if expected is None or len(expected) != case.batch_size:
        return ["unverified"], {"reason": "missing reference rows"}
    results = []
    examples = {}
    for i, answer in enumerate(expected):
        row = {key: array[i] for key, array in out.items()}
        decision = verdict(case.query, row, answer, arithmetic)
        if (
            decision == "fail"
            and case.query in ("nearest_selected", "closest_point", "knn")
            and _computed_nearest(
                geometry, case, inputs["points"][i], row, answer, arithmetic
            )
        ):
            decision = "ambiguous"
        if (
            decision == "fail"
            and case.query == "first_hit"
            and _computed_first(geometry, inputs, i, row, answer, arithmetic)
        ):
            decision = "ambiguous"
        results.append(decision)
        if decision != "pass" and len(examples) < 8:
            examples[i] = {
                "verdict": decision,
                "expected": answer,
                "actual": {key: v.tolist() for key, v in row.items()},
            }
    return results, examples


def score_evidence(geometry, case, inputs, out, query):
    """Check ranking and closed caps in the actual Sengi score domain.

    This can reject answers that agree with exact geometry. It cannot certify
    geometry, which is checked separately against the independent reference.
    """
    import warp as wp

    from benchmarks.queries.witness import triangle_score_kernel, triangle_scores

    evaluate = triangle_score_kernel(query)
    device = wp.get_device()
    n = len(geometry.arrays["faces"])
    if case.query == "knn":
        ids = out["id"]
        slots = np.nonzero((ids >= 0) & (ids < n))
        scores = np.full(ids.shape, np.inf, np.float32)
        replay = scores.copy()
        if len(slots[0]):
            scores[slots], replay[slots] = triangle_scores(
                evaluate,
                query.primitive,
                geometry,
                inputs["points"][slots[0]],
                ids[slots],
                device,
            )
        return scores, replay

    # Compare against a flat evaluation on the two-face contact fixtures.
    # An erroneous strict comparison at equality must fail even when it
    # happens to agree with the exact geometric answer.
    ids = np.tile(np.arange(n, dtype=np.int32), case.batch_size)
    scores, _ = triangle_scores(
        evaluate,
        query.primitive,
        geometry,
        np.repeat(inputs["points"], n, axis=0),
        ids,
        device,
    )
    if not np.all(np.isfinite(scores) & (scores >= 0)):
        raise ValueError("invalid radius scores")
    matches = scores.reshape(-1, n) <= np.square(inputs["radii"][:, None])
    return {
        "radius_count": matches.sum(axis=1),
        "radius_any": matches.any(axis=1),
        "radius_accumulate": matches @ (1 + np.arange(n) % 13),
    }[case.query]
