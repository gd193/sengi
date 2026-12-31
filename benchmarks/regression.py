"""Comparison statistics, regression thresholds and evidence reports."""

import csv
import json
from statistics import median

from benchmarks.codegen import STATS
from benchmarks.execution import (
    INVALID_OUTPUTS,
    comparable,
)
from benchmarks.results import (
    atomic_file,
)
from benchmarks.storage import (
    save_record,
)

RUNS_REQUIRED = 3
INCONCLUSIVE = 3


def milliseconds(rows):
    medians = [row["median_ms"] for row in rows]
    center = median(medians)
    return {
        "median_ms": center,
        "mad_ms": median(abs(value - center) for value in medians),
        "run_medians_ms": medians,
    }


def changes(base, candidate):
    old, new = base["kernels"], candidate["kernels"]
    changes = {
        name: {"base": old.get(name), "candidate": new.get(name)}
        for name in sorted(old.keys() | new.keys())
        if old.get(name) != new.get(name)
    }
    for name, pair in changes.items():
        before, after = pair["base"], pair["candidate"]
        kind = "new" if before is None else "removed" if after is None else "changed"
        print(f"{kind:7} {name}")
        for side, kernels in pair.items():
            for kernel in kernels or ():
                stats = "  ".join(
                    f"{key}={kernel[key] if kernel[key] is not None else 'n/a'}"
                    for key in STATS
                )
                print(f"  {side:9} {stats}")
    return changes


def verdict(base, candidate):
    if base is None:
        return "new"
    threshold = max(2 * base["mad_ms"], 0.03 * base["median_ms"])
    deltas = [value - base["median_ms"] for value in candidate["run_medians_ms"]]
    if len(deltas) == 1:
        if abs(deltas[0]) <= threshold:
            return "inconclusive"
        return "directionally faster" if deltas[0] < 0 else "directionally slower"
    if (
        len(deltas) >= RUNS_REQUIRED
        and sum(d > threshold for d in deltas) >= RUNS_REQUIRED
    ):
        return "regression"
    if all(d < -threshold for d in deltas):
        return "faster"
    return "same"


def report(output, record):
    save_record(output / "changed.json", record)

    def csv_rows(stream):
        from io import StringIO

        buffer = StringIO()
        fields = (
            "case",
            "order",
            "base_median_ms",
            "candidate_median_ms",
            "change_pct",
            "base_mad_ms",
            "verdict",
            "validation",
            "reference",
            "reference_median_ms",
            "sengi_over_reference",
            "reference_status",
            "disputed_ratio",
        )
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for row in record["rows"]:
            values = {key: row.get(key) for key in fields}
            for name, ref in (row["references"] or {"unchecked": {}}).items():
                writer.writerow(
                    values
                    | {
                        "reference": name,
                        "reference_median_ms": ref.get("median_ms"),
                        "reference_status": ref.get("status"),
                        "disputed_ratio": ref.get("disputed_ratio"),
                        "sengi_over_reference": ref.get("sengi_over_reference"),
                    }
                )
        stream.write(buffer.getvalue().encode())

    atomic_file(output / "changed.csv", csv_rows)


def show(record):
    rows = record["rows"]
    if rows:
        print(
            "Order | Case | Base ms | Candidate ms | Change % | Base MAD ms | Verdict | Output | Reference ms / Sengi ratio"
        )
        for row in rows:

            def fmt(key, row=row):
                return f"{row[key]:.6g}" if row.get(key) is not None else "—"

            refs = (
                ", ".join(
                    f"{name} {ref['median_ms']:.6g} / {ref['sengi_over_reference']:.3f}"
                    for name, ref in row["references"].items()
                    if "sengi_over_reference" in ref
                )
                or "unchecked"
            )
            print(
                " | ".join(
                    [
                        row["order"],
                        row["case"],
                        *map(
                            fmt,
                            (
                                "base_median_ms",
                                "candidate_median_ms",
                                "change_pct",
                                "base_mad_ms",
                            ),
                        ),
                        row["verdict"],
                        row["validation"],
                        refs,
                    ]
                )
            )
    for row in rows:
        failures = {
            check["reason"]
            for run in row["runs"]
            for check in run.get("checks", {}).values()
            if check["status"] == "xpass"
        }
        for reason in sorted(failures):
            print(f"XPASS {row['case']}: {reason}")
    for build in record["builds"]:
        if build["verdict"] == "regression":
            print(
                f"Uncached build regression {build['fixture']}: {build['base_median_ms']} -> {build['median_ms']} ms"
            )
    summary = record["summary"]
    if summary["exit_status"] == INCONCLUSIVE:
        print(
            f"INCONCLUSIVE: GPU controls drifted after retry. Re-record main's baseline with "
            f"`python -m benchmarks changed --record-baseline --base {record['base']} --arithmetic {record['arithmetic']}` "
            "in a main worktree using the same reference binaries."
        )
    print(
        f"{summary['changed_kernels']} changed/new/removed kernels, {summary['scoped_cases']} scoped cases"
    )
    print(
        "Wall time "
        + ", ".join(
            f"{phase} {seconds:.2f} s"
            for phase, seconds in record["wall_seconds"].items()
        )
    )


def row(case, current, base):
    candidate = milliseconds(current)
    row = {
        "case": f"{case['geometry']}/{case['size']} {case['query']} {case['metric']} {case['workload']} "
        f"n={case['batch_size']} seed={case['seed']} {json.dumps(case['parameters'], sort_keys=True)}",
        "order": case["order"],
        "candidate_median_ms": candidate["median_ms"],
        "candidate_mad_ms": candidate["mad_ms"],
        "run_medians_ms": candidate["run_medians_ms"],
        "runs": current,
        "verdict": verdict(base, candidate),
        "validation": next(
            (
                run["validation"]
                for run in current
                if run["validation"] in INVALID_OUTPUTS
            ),
            current[0]["validation"],
        ),
        "references": {},
    }
    if base:
        if base["order"] != case["order"]:
            raise ValueError("baseline and candidate query orders differ")
        base_ms = base["median_ms"]
        row.update(
            base_median_ms=base_ms,
            base_mad_ms=base["mad_ms"],
            change_pct=100 * (candidate["median_ms"] / base_ms - 1),
            base_run_medians_ms=base["run_medians_ms"],
            launches=base["launches"],
        )
        for name, ref in base["references"].items():
            summary = {
                key: ref[key] for key in ("median_ms", "status", "reason") if key in ref
            }
            if name in base["disputed_references"]:
                summary["status"] = "disputed"
                if "median_ms" in ref and all(
                    comparable(run["metadata"], ref["metadata"])
                    and run["validation"] not in INVALID_OUTPUTS
                    for run in current
                ):
                    summary["disputed_ratio"] = (
                        candidate["median_ms"] / ref["median_ms"]
                    )
            elif "median_ms" in ref and all(
                comparable(run["metadata"], ref["metadata"])
                and run["validation"] not in INVALID_OUTPUTS
                and run["checks"][name]["status"] in ("pass", "sample support")
                for run in current
            ):
                summary["sengi_over_reference"] = (
                    candidate["median_ms"] / ref["median_ms"]
                )
            row["references"][name] = summary
    return row
