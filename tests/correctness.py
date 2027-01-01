"""Standalone, untimed Sengi triangle checks against CGAL and analytic oracles."""

import argparse
import os
import subprocess
import sys
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace

import numpy as np

from benchmarks.assets import Geometry, load_geometry
from benchmarks.cases import Case
from benchmarks.gpu import cache_defaults, selected_device
from benchmarks.workloads import (
    LOCAL_QUERIES,
    RAY_MODES,
    REPLAY_SWEEPS,
    TRIANGLE_MODES,
    make_inputs,
    mesh_batches,
)


def contacts(queries):
    # Reduced from the original FP32 inputs, seed 404, batch 8192.
    # Row 0 preserves the difficult input. Rows 1 and 2 bracket the contact.
    for name, modes, vertices, faces in [
        (
            "armadillo-2386",
            RAY_MODES,
            [
                [0.6933804750442505, 0.8787179589271545, -0.5015286803245544],
                [0.7148857712745667, 0.8511857986450195, -0.4879066050052643],
                [0.7023717164993286, 0.8747496604919434, -0.4546928107738495],
                [0.7485753297805786, 0.8377833962440491, -0.39822766184806824],
            ],
            [[0, 3, 1], [3, 0, 2]],
        ),  # faces 563 and 4442
        (
            "sphere-810",
            ("radius_any", "radius_count", "radius_accumulate"),
            [
                [-0.14786548912525177, 0.43994268774986267, 0.885768711566925],
                [-0.1478378176689148, 0.44384765625, 0.8838230967521667],
                [-0.15189336240291595, 0.442340224981308, 0.8838911652565002],
                [-0.14380741119384766, 0.4414448142051697, 0.8856894969940186],
            ],
            [[1, 2, 0], [1, 0, 3]],
        ),  # faces 394386 and 394417
    ]:
        v = np.float32(vertices)
        g = Geometry(
            name, "pair", "triangles", {"vertices": v, "faces": np.int32(faces)}
        )
        jobs = []
        for q in modes:
            if q not in queries:
                continue
            case = Case(q, name, "pair", batch_size=3)
            x = make_inputs(case, g)
            delta = np.array([0.0, -1e-5, 1e-5])
            if q in RAY_MODES:
                d = np.array(
                    [0.4525265693664551, -0.7477992177009583, -0.4858148396015167]
                )
                o = np.array(
                    [-0.3682878017425537, 2.654755115509033, 0.7081825733184814]
                )
                normal = np.cross(d, v[3].astype(float) - v[0])
                x["origins"][:] = o + delta[:, None] * normal / np.linalg.norm(normal)
                x["directions"][:] = d
            else:
                x["points"][:] = [
                    -0.13313028216362,
                    0.3939894139766693,
                    0.8726854920387268,
                ]
                x["radii"][:] = float(np.float32(0.05)) + delta
            jobs.append((case, x))
        if jobs:
            yield g, jobs


def fixtures(args):
    yield from contacts(args.query)
    if args.contacts_only:
        return
    scope = REPLAY_SWEEPS["slow" if args.slow else "fast"]
    for mesh in scope["geometry"]:
        for size in scope["size"]:
            geo = load_geometry(mesh, size)
            draws = mesh_batches(geo)
            jobs = []
            for q in args.query:
                # Take a deterministic subset of the replay fixture, retaining
                # its RNG stream. A full-area sampling control has a known PDF.
                work = "near_surface" if q in LOCAL_QUERIES else "gaussian"
                case = Case(q, mesh, size, work, batch_size=8192)
                x = make_inputs(case, geo, draws=draws)
                n = args.rows
                if q == "sample_boundary":
                    n = max(n, 1024)
                    x["radii"].fill(np.inf)
                jobs.append(
                    (replace(case, batch_size=n), {k: a[:n] for k, a in x.items()})
                )
            yield geo, jobs


def check(args):
    from tests.support._geometry_checks import answers, assess, score_evidence

    counts = Counter()
    for geo, jobs in fixtures(args):
        print(
            f"{geo.name}/{geo.size} ({len(geo.arrays['faces'])} triangles)", flush=True
        )
        expected = [answers(geo, case, x) for case, x in jobs]
        if args.prepare:
            continue
        import warp as wp

        from benchmarks.adapters import sengi
        from benchmarks.timing import bind_kernel
        from sengi.boundary.robin import prepare_robin
        from sengi.boundary.sampling import prepare_boundary_sample
        from sengi.util.precision import CFP32, FP32

        index, source = sengi.prepare(geo, builder=args.builder, cached=False)
        modes = {case.query for case, _ in jobs}
        boundary = sengi.prepare_boundary(index, source, modes)
        robin = prepare_robin(boundary, 1.0) if "robin_radius" in modes else None
        for mode in (FP32, CFP32):
            if args.arithmetic and mode.name != args.arithmetic:
                continue
            sampling = (
                prepare_boundary_sample(index.spec, boundary, arithmetic=mode)
                if "sample_boundary" in modes
                else None
            )
            for (case, x), answer in zip(jobs, expected, strict=True):
                call, flat, shapes = sengi.kernel_inputs(
                    case,
                    index,
                    x,
                    boundary=boundary,
                    sampling=sampling,
                    robin=robin,
                    arithmetic=mode.name,
                )
                launch = bind_kernel(
                    call.kernel,
                    call.kernel_arguments,
                    flat,
                    case.batch_size,
                    wp.get_device(),
                    call.block_dim,
                    shapes,
                )
                launch()
                out = sengi.decode_outputs(case, [v.numpy() for v in launch.outputs])
                evidence = None
                if case.query == "knn" or (
                    case.size == "pair" and case.query.startswith("radius_")
                ):
                    query = sengi.bound_query(case, index.spec, arithmetic=mode)
                    evidence = score_evidence(geo, case, x, out, query)
                decisions, detail = assess(
                    geo, case, x, out, answer, mode.name, evidence
                )
                counts.update(decisions)
                print(
                    mode.name,
                    case.query,
                    dict(Counter(decisions)),
                    detail or "",
                    flush=True,
                )
    if args.prepare:
        print("Prepared geometric references only")
        return 0
    print("Verdicts", dict(counts))
    return int(not counts or counts["fail"] + counts["unverified"] > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=lambda s: s.split(","), default=TRIANGLE_MODES)
    parser.add_argument("--arithmetic", choices=("fp32", "cfp32"))
    parser.add_argument("--builder", choices=("sah", "lbvh"), default="sah")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--slow", action="store_true", help="all 24 mesh tiers")
    scope.add_argument("--contacts-only", action="store_true")
    parser.add_argument(
        "--rows", type=int, default=16, help="rows of each seeded fixture (1 to 8192)"
    )
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--prepare",
        action="store_true",
        help="populate the independent CPU oracle cache only",
    )
    backend.add_argument(
        "--gpu", help="run Sengi on the specified physical CUDA device or UUID"
    )
    args = parser.parse_args(argv)
    if set(args.query) - set(TRIANGLE_MODES) or not 1 <= args.rows <= 8192:
        parser.error("expected triangle query names and 1 to 8192 rows")
    if args.contacts_only and args.query == TRIANGLE_MODES:
        args.query = [
            q for q in TRIANGLE_MODES if q in RAY_MODES or q.startswith("radius_")
        ]
    if args.contacts_only and any(
        q not in RAY_MODES and not q.startswith("radius_") for q in args.query
    ):
        parser.error("contact fixtures require a ray or radius query")
    cache_defaults()
    if args.gpu is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"
    try:
        with selected_device(args.gpu) if args.gpu is not None else nullcontext():
            print(
                f"Sengi device={args.gpu or 'cpu'} builder={args.builder} leaf_size=4"
            )
            return check(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
