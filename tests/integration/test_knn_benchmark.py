"""Benchmark runs persist point-KNN failures and validated answers."""

import csv
from contextlib import nullcontext

import numpy as np
import pytest
import warp as wp

from benchmarks.adapters import sengi
from benchmarks.assets import Geometry
from benchmarks.cases import Case
from benchmarks.cli import main
from benchmarks.execution import Job, Timing
from benchmarks.queries import validation


@pytest.mark.parametrize("dimension", [2, 3])
def test_point_knn_uses_squared_caps_and_scores(dimension):
    if not wp.is_cuda_available():
        pytest.skip("benchmark adapter requires CUDA")
    points = np.zeros((3, dimension), dtype=np.float32)
    points[:, 0] = [0.0, 2.0, 3.0]
    name = f"points{dimension}"
    geometry = Geometry(name, "3", name, {"points": points})
    case = Case("knn", name, "3", workload="uniform", batch_size=2, parameters={"k": 3})
    inputs = {
        "points": points[[0, 0]],
        "radii": np.array([4.0, 3.0], dtype=np.float32),
    }
    ((_, result, _, _),) = sengi.execute(geometry, [Job(case, inputs, "fixture")],
                                         Timing(builder="lbvh", repeats=1))
    np.testing.assert_array_equal(result["status"], [1, 1])
    np.testing.assert_array_equal(result["count"], [2, 1])
    np.testing.assert_array_equal(result["distance"], [[0.0, 4.0, np.inf], [0.0, np.inf, np.inf]])
    np.testing.assert_array_equal(result["id"], [[0, 1, -1], [0, -1, -1]])


@pytest.mark.parametrize("failure_stage", ["prepare", "execute", "validate", None])
def test_point_knn_run_persists_failures(tmp_path, monkeypatch, failure_stage):
    monkeypatch.setattr("benchmarks.gpu.selected_device", lambda selector: nullcontext({}))
    output = tmp_path / "run"

    def execute(geometry, jobs, options, **kwargs):
        if failure_stage == "prepare":
            raise RuntimeError("deliberate prepare failure")
        for job in jobs:
            if failure_stage == "execute":
                raise RuntimeError("deliberate execute failure")
            result = {
                "distance": np.zeros((1, 1), np.float32),
                "id": np.zeros((1, 1), np.int32),
                "count": np.ones(1, np.int32),
                "status": np.ones(1, np.int32),
            }
            yield job, result, [0.1], {"device": options.device, "launches": 1}

    monkeypatch.setattr(sengi, "execute", execute)

    if failure_stage == "validate":

        def fail_validation(*args, **kwargs):
            raise RuntimeError("deliberate validate failure")

        monkeypatch.setattr(validation, "validate", fail_validation)

    status = main(
        [
            "run",
            "--adapter",
            "sengi",
            "--mesh",
            "points2",
            "--size",
            "1",
            "--query",
            "knn",
            "--workload",
            "uniform",
            "--count",
            "1",
            "--param",
            "k=1",
            "--repeats",
            "1",
            "--output",
            str(output),
        ]
    )

    with (output / "summary.csv").open() as report:
        (row,) = csv.DictReader(report)
    assert row["query"] == "knn"
    assert row["geometry"] == "points2"
    if failure_stage is None:
        assert status == 0
        assert row["status"] == "unchecked"
        assert float(row["median_ms"]) == 0.1
    else:
        assert status == 1
        assert row["status"] == "failed"
        (result,) = (output / "results").glob("*.json")
        assert f"deliberate {failure_stage} failure" in result.read_text()
