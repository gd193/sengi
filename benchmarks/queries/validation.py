"""Check output contracts and compare results from GPU query implementations."""

import hashlib

import numpy as np

from benchmarks.cases import CATALOG

FLOAT_TOL = 3e-5
WINNERS = {"closest_point", "nearest_selected", "closest_silhouette", "first_hit"}


def _close(a, b):
    return np.isclose(a, b, atol=FLOAT_TOL, rtol=FLOAT_TOL)


def _primitive_count(geometry):
    if geometry.primitive == "triangles":
        return len(geometry.arrays["faces"])
    if geometry.primitive.startswith("points"):
        return len(geometry.arrays["points"])
    return len(geometry.arrays["starts"])


def _sample_support(out, geometry, inputs, details, prefix):
    ids, pdf = out["id"], out["pdf"]
    accepted = out["status"] == 1
    valid = (ids >= 0) & (ids < _primitive_count(geometry))
    ok = (accepted == valid) & (accepted | ((ids == -1) & (pdf == 0)))
    ok[valid] &= np.isfinite(pdf[valid]) & (pdf[valid] > 0)
    ok[valid] &= _close(np.linalg.norm(out["normal"][valid], axis=1), 1)
    ok[valid] &= (
        np.linalg.norm(out["point"][valid] - inputs["points"][valid], axis=1)
        <= inputs["radii"][valid] + FLOAT_TOL
    )
    area = np.divide(
        1.0,
        pdf.astype(np.float64),
        where=accepted & (pdf > 0),
        out=np.zeros(len(pdf), dtype=np.float64),
    )
    details[prefix] = {
        "attempts": len(pdf),
        "accepted": int(accepted.sum()),
        "null_fraction": float((~accepted).mean()),
        "pdf_weighted_integral": float(area.mean()),
        "standard_error": float(area.std(ddof=1) / np.sqrt(len(area)))
        if len(area) > 1
        else None,
    }
    return ok, area


def sample_area_is_resolved(details):
    tolerance = FLOAT_TOL + 6 * details["area_difference_se"]
    smaller_area = min(
        details[key]["pdf_weighted_integral"]
        for key in ("sampling", "reference_sampling")
    )
    return tolerance <= 0.1 * smaller_area


def _check_winners(case, geometry, inputs, out, ok):
    ids = out["id"]
    found = out["status"] == 1
    valid = ids >= 0
    if case.query != "closest_silhouette":
        valid &= ids < _primitive_count(geometry)
    ok &= (found == valid) & (found | (ids == -1))
    misses = out["distance"][~found]
    if case.query == "first_hit":
        ok[~found] &= misses == inputs["max_t"][~found]
    else:
        ok[~found] &= np.isposinf(misses)
    distance = out["distance"][found]
    if case.query == "first_hit":
        ok[found] &= (distance >= inputs["min_t"][found]) & (
            distance <= inputs["max_t"][found]
        )
        ok &= out["hit"] == found
        ok[found] &= np.isfinite(distance)
    else:
        ok[found] &= (
            np.isfinite(distance)
            & (distance >= 0)
            & (distance <= inputs["radii"][found] + FLOAT_TOL)
        )
        if case.metric != "angular":
            reported = np.linalg.norm(
                out["point"][found] - inputs["points"][found], axis=1
            )
            ok[found] &= _close(distance, reported)


def _check_lists(case, geometry, inputs, out, ok, details, sengi_arithmetic, score_evidence):
    ids, distance, count = (out[key] for key in ("id", "distance", "count"))
    slots = np.arange(ids.shape[1])[None, :] < count[:, None]
    valid = (ids >= 0) & (ids < _primitive_count(geometry)) & np.isfinite(distance)
    ok &= np.where(slots, valid, (ids == -1) & np.isposinf(distance)).all(axis=1) & (
        count >= 0
    )
    overflow = count > ids.shape[1]
    sorted_ids = np.sort(ids, axis=1)
    ok &= ((sorted_ids[:, 1:] < 0) | (np.diff(sorted_ids, axis=1) != 0)).all(axis=1)
    if case.query == "all_hits":
        ok &= out["status"] == np.where(overflow, -2, count > 0)
        if "excluded" in inputs:
            ok &= (~slots | (ids != inputs["excluded"][:, None])).all(axis=1)
        in_range = (distance >= inputs["min_t"][:, None]) & (
            distance <= inputs["max_t"][:, None]
        )
    else:
        ok &= ~overflow & ((out["status"] == 1) == (count > 0))
        ordered = (distance[:, :-1] <= distance[:, 1:]).all(axis=1)
        # Fast FP32 square root can reverse adjacent rounded distances.
        # Require exact replay of the distances and nondecreasing raw scores.
        if score_evidence is not None:
            scores, replay = score_evidence
            ordered = (scores[:, :-1] <= scores[:, 1:]).all(axis=1)
            ok &= np.where(slots, np.isfinite(scores) & (scores >= 0) & (replay == distance),
                           np.isposinf(scores)).all(axis=1)
        elif (sengi_arithmetic == "fp32" and geometry.primitive == "triangles"
                and case.metric == "euclidean" and not ordered.all()):
            from benchmarks.queries.witness import check_knn_order

            check_knn_order(case, geometry, inputs, out, ok, ordered, details)
        ok &= ordered
        in_range = (distance >= 0) & (distance <= inputs["radii"][:, None] + FLOAT_TOL)
    ok &= (~slots | in_range).all(axis=1)


def _compare(case, actual, expected):
    n = len(actual["status"])
    failures = {}
    for key in CATALOG[case.query].outputs:
        if key in {"id", "point"} and (case.query in WINNERS or case.query == "knn"):
            continue
        a, b = actual[key], expected[key]
        if case.query == "all_hits" and key in {"id", "distance"}:
            if key == "id":
                continue  # A shared-edge crossing may name either incident face.
            complete = (actual["status"] != -2) & (expected["status"] != -2)
            distances = [
                np.sort(
                    np.where(out["id"][complete] >= 0, out[key][complete], np.inf),
                    axis=1,
                )
                for out in (actual, expected)
            ]
            bad = np.flatnonzero(complete)[~_close(*distances).all(axis=1)]
        elif key == "distance" and case.query in WINNERS:
            found = (actual["status"] == 1) & (expected["status"] == 1)
            bad = np.flatnonzero(found)[~_close(a[found], b[found])]
        elif key == "distance" and case.query == "knn":
            slots = np.arange(a.shape[1])[None, :] < actual["count"][:, None]
            bad = np.flatnonzero(~(_close(a, b) | ~slots).all(axis=1))
        else:
            if key == "value" and case.query == "radius_accumulate":
                # Integer face weights sum exactly in FP32 through 2**24.
                exact = (
                    (np.maximum(a, b) < 2**24) & (a == np.floor(a)) & (b == np.floor(b))
                )
                cells = np.where(exact, a == b, _close(a, b))
            else:
                cells = _close(a, b) if key == "distance" else a == b
            bad = np.flatnonzero(~cells.reshape(n, -1).all(axis=1))
        if bad.size:
            failures[key] = bad
    return failures


def _example_values(arrays, indices):
    result = {}
    for key, array in arrays.items():
        values = np.asarray(array)[indices]
        if np.issubdtype(values.dtype, np.floating) and not np.isfinite(values).all():
            safe = values.astype(object)
            for marker, mask in (
                ("inf", np.isposinf(values)),
                ("-inf", np.isneginf(values)),
                ("nan", np.isnan(values)),
            ):
                safe[mask] = marker
            values = safe
        result[key] = values.tolist()
    return result


def carried_dispute(status, detail, previous_status, previous_detail):
    """Only the same disagreement with the same reference may carry forward."""
    return (
        status in {"xfail", "mismatch"}
        and status == previous_status
        and not detail.get("contract_failed_rows")
        and bool(detail.get("dispute_sha256"))
        and detail["dispute_sha256"] == previous_detail.get("dispute_sha256")
    )


def matches_expected_mismatch(case, details, expectation):
    """Match the complete set of failing comparisons and their recorded values."""
    if (
        details.get("contract_failed_rows")
        or details.get("failed_rows") != len(expectation.rows)
        or details.get("mismatched_fields")
        != {field.field: list(expectation.rows) for field in expectation.fields}
    ):
        return False
    for field in expectation.fields:
        for side, witness in (
            ("actual", field.reference),
            ("expected", field.sengi),
        ):
            outputs = details[side]
            values = outputs[field.field]
            if field.field != "distance":
                if tuple(values) != witness:
                    return False
                continue
            if case.query == "all_hits":
                values = [
                    sorted(t for t, face in zip(row, ids, strict=True) if face >= 0)
                    for row, ids in zip(values, outputs["id"], strict=True)
                ]
            for value, recorded in zip(values, witness, strict=True):
                if np.shape(value) != np.shape(recorded) or not np.all(
                    _close(np.asarray(value, dtype=float), recorded)
                ):
                    return False
    return True


def validate(case, geometry, inputs, actual, expected=None, *, sengi_arithmetic=None, score_evidence=None):
    """Return validation status and reproducible mismatch details."""
    mode, n = case.query, case.batch_size
    details = {"seed": case.seed}
    missing = set(CATALOG[mode].outputs) - actual.keys()
    if missing:
        return "mismatch", dict(details, missing_fields=sorted(missing))
    dim = inputs.get("points", inputs.get("origins", np.empty((n, 0)))).shape[-1]
    dimensions = {"point": dim, "normal": dim}
    if mode in {"all_hits", "knn"}:
        width = (
            case.parameters.get("k", 4)
            if mode == "knn"
            else case.parameters.get(
                "max_hits", 4 if case.workload == "builtin" else 16
            )
        )
        dimensions.update(distance=width, id=width)
    invalid = [
        key
        for key in CATALOG[mode].outputs
        if np.shape(actual[key])
        != ((n, dimensions[key]) if key in dimensions else (n,))
    ]
    if invalid:
        return "mismatch", dict(details, wrong_batch_fields=invalid)

    ok = (actual["status"] == 0) | (actual["status"] == 1)
    if mode == "all_hits":
        ok |= actual["status"] == -2
        details["truncated_rows"] = int(np.count_nonzero(actual["status"] == -2))
    status = "unchecked"
    if mode == "sample_boundary":
        rows, integral = _sample_support(actual, geometry, inputs, details, "sampling")
        ok &= rows
        if expected is not None:
            rows, reference = _sample_support(
                expected, geometry, inputs, details, "reference_sampling"
            )
            ok &= rows
            difference = integral - reference
            se = float(difference.std(ddof=1) / np.sqrt(n)) if n > 1 else None
            mean = float(difference.mean())
            details.update(area_difference=mean, area_difference_se=se)
            counts = (
                details["sampling"]["accepted"],
                details["reference_sampling"]["accepted"],
            )
            tolerance = FLOAT_TOL + 6 * se if se is not None else None
            details["area_tolerance"] = tolerance
            if max(counts) >= 16 and abs(mean) > tolerance:
                status = "mismatch"
                details["area_check"] = "mismatch"
                from benchmarks.results import array_digest, digest

                details["dispute_sha256"] = digest(
                    [array_digest(actual), array_digest(expected)]
                )
            elif min(counts) >= 16 and not sample_area_is_resolved(details):
                details["area_check"] = (
                    "uncertainty exceeds 10% of the smaller area estimate"
                )
            elif min(counts) >= 16:
                status = "sample support"
                details["area_check"] = "consistent"
            else:
                details["area_check"] = "insufficient accepted samples"
    elif mode in WINNERS:
        _check_winners(case, geometry, inputs, actual, ok)
        details["hit_rate"] = float((actual["status"] == 1).mean())
    elif mode in {"knn", "all_hits"}:
        _check_lists(case, geometry, inputs, actual, ok, details, sengi_arithmetic, score_evidence)
        details["hit_rate"] = float((actual["count"] > 0).mean())
    elif mode in {"star_radius", "robin_radius"}:
        distance = actual["distance"]
        ok &= (actual["status"] == 1) & (
            np.isfinite(distance)
            & (distance >= 0)
            & (distance <= inputs["radii"] + FLOAT_TOL)
        )
        details["cap_frequency"] = float(_close(distance, inputs["radii"]).mean())
    elif mode in {"classify_point", "classify_box"}:
        ok &= (actual["status"] == 1) & np.isin(actual["value"], [-1, 0, 1])
    elif "value" in actual:
        value = actual["value"]
        ok &= np.isfinite(value) & (value >= 0) & (value == np.floor(value))
        if mode in {"aabb_overlap", "radius_any", "region_any", "any_hit"}:
            ok &= value <= 1
        if mode in {"region_any", "region_count"}:
            ok &= actual["status"] == 1
        else:
            ok &= actual["status"] == (value > 0)
        details["hit_rate"] = float((value > 0).mean())

    if not ok.all():
        details["contract_failed_rows"] = int(np.count_nonzero(~ok))
    failures = {}
    if expected is not None and mode != "sample_boundary":
        failures = _compare(case, actual, expected)
        if (
            mode
            in {"first_hit", "closest_point", "nearest_selected", "knn", "all_hits"}
            and ok.all()
        ):
            from benchmarks.queries.witness import witness_failures

            if np.any(expected["id"] >= _primitive_count(geometry)):
                return "mismatch", dict(details, invalid_peer_ids=True)
            for answer, peer in ((actual, expected), (expected, actual)):
                for field, rows in witness_failures(
                    case, geometry, inputs, answer, peer, FLOAT_TOL
                ).items():
                    failures[field] = (
                        np.union1d(failures[field], rows) if field in failures else rows
                    )
        if failures:
            details["mismatched_fields"] = {
                field: indices[:16].tolist() for field, indices in failures.items()
            }
            for indices in failures.values():
                ok[indices] = False
        status = "pass"
    if not ok.all():
        bad = np.flatnonzero(~ok)
        # Hash all disputed rows and values. Only examples are expanded into JSON.
        signature = hashlib.sha256()
        for field, indices in sorted(failures.items()):
            signature.update(field.encode())
            signature.update(indices.tobytes())
        signature.update(bad.tobytes())
        for arrays in (actual, expected or {}):
            for name, array in sorted(arrays.items()):
                signature.update(name.encode())
                for start in range(0, len(bad), 65536):
                    signature.update(array[bad[start : start + 65536]].tobytes())
        details["dispute_sha256"] = signature.hexdigest()
        examples = bad[:16]
        details.update(
            failed_rows=len(bad),
            query_indices=examples.tolist(),
            actual=_example_values(actual, examples),
        )
        if expected is not None:
            details["expected"] = _example_values(expected, examples)
        return "mismatch", details
    return status, details
