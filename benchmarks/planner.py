"""Canonical workload and adapter selection for every benchmark workflow."""

import itertools
from collections import defaultdict
from dataclasses import asdict, replace
from types import SimpleNamespace

from benchmarks import assets, cases, workloads
from benchmarks.adapters import native, sengi, warp
from benchmarks.execution import selected_suite
from benchmarks.results import digest

ADAPTERS = ("sengi", "warp", *native.NAMES)


def support(name, case, primitive, closed):
    reason = cases.geometry_support(case, primitive, closed)
    if reason:
        return reason
    if name in ("sengi", "warp"):
        return (sengi if name == "sengi" else warp).support(case, primitive, closed)
    return native.support(name, case, primitive, closed)


def query_orders(preset, requested, geometry, primitive, metric):
    """Use paired timings only for the large mesh regression sweep."""
    eligible = primitive == "triangles" and metric == "euclidean"
    if requested:
        if requested != "original" and not eligible:
            raise ValueError("Morton ordering requires Euclidean triangle mesh cases")
        return (requested,)
    if eligible and geometry not in workloads.BUILTINS:
        if preset == "baseline" and geometry in workloads.TRIANGLE_BASELINE:
            return ("morton", "original")
        if preset in ("mesh", "boundary"):
            return ("morton",)
    return ("original",)


def workload_id(case):
    """Keep the saved mesh IDs and expected mismatches independent of scheduling."""
    spec = asdict(case)
    del spec["order"]
    return digest(spec)


def plan(args):
    assets_by_name = assets.discover_assets(args.assets)
    preset = selected_suite(args)
    requested = args.order
    if preset == "correctness" and requested not in (None, "original"):
        raise ValueError("correctness snapshots require original order and fp32")
    if requested == "presorted" and set(args.adapter or ()) - {"sengi", "warp"}:
        raise ValueError("presorted diagnostics support only Sengi and Warp")
    defaults = ADAPTERS
    if preset == "correctness":
        defaults = ("sengi", "warp", "cubql", "fcpw")
    elif requested == "presorted":
        defaults = ("sengi", "warp")
    elif preset == "mesh" and not set(args.mesh or ()).intersection(workloads.BUILTINS):
        defaults = ("sengi", "warp", "cubql", "fcpw", "optix")
    selected = args.adapter or defaults
    if preset == "correctness" and "sengi" not in selected:
        raise ValueError("correctness snapshots require the Sengi adapter")
    if unknown := set(selected).difference(ADAPTERS):
        raise ValueError(f"unknown adapter(s): {sorted(unknown)}")
    if args.query and (unknown := set(args.query).difference(cases.CATALOG)):
        raise ValueError(f"unknown queries: {sorted(unknown)}")

    def axis(requested, preset_values):
        if not requested:
            return preset_values
        if args.suite and "*" not in preset_values and "*" not in requested:
            return [value for value in requested if value in preset_values]
        return requested if "*" not in requested else preset_values

    jobs = {}
    for selectors in workloads.SUITES[preset]:
        queries = selectors["query"]
        if args.query:
            queries = [query for query in args.query if query in queries]
        if not queries:
            continue
        if args.mesh and "*" in args.mesh:
            if all(name in workloads.BUILTINS for name in selectors["geometry"]):
                continue
            geometries = tuple(assets_by_name)
        else:
            geometries = axis(args.mesh, selectors["geometry"])
        for geometry in geometries:
            asset = assets_by_name.get(geometry)
            if asset is None and geometry not in workloads.BUILTINS:
                raise ValueError(f"unknown geometry {geometry}")
            sizes = axis(args.size, selectors.get("size", ("*",)))
            if "*" in sizes:
                sizes = tuple(asset.variants) if asset else ("1024",)
            for size in sizes:
                size = str(size)
                if asset and size not in asset.variants:
                    if args.mesh and args.size:
                        raise ValueError(f"{geometry} has no tier {size}")
                    continue
                primitive, closed = (
                    ("triangles", asset.closed)
                    if asset
                    else workloads.geometry_info(geometry, size)
                )
                default_workload = selectors.get("workload", ("gaussian",))
                if args.mesh and not args.suite and primitive != "triangles":
                    default_workload = ("gaussian",)
                axes = (
                    queries,
                    args.workload or default_workload,
                    args.count or selectors.get("batch_size", (512,)),
                    args.seed or selectors.get("seed", (404,)),
                    axis(args.metric, selectors.get("metric", ("euclidean",))),
                )
                for query, workload, n, seed, metric in itertools.product(*axes):
                    parameters = dict(selectors.get("parameters", {}))
                    parameters.update(args.params)
                    case = cases.Case(
                        query=query,
                        geometry=geometry,
                        size=size,
                        workload=workload,
                        batch_size=n,
                        seed=seed,
                        metric=metric,
                        parameters=parameters,
                    )
                    key = workload_id(case)
                    adapters = {
                        name: support(name, case, primitive, closed)
                        for name in selected
                    }
                    if preset == "correctness":
                        for name in adapters:
                            if name not in defaults or (
                                name == "warp"
                                and warp.internal_precision(case) != "fp32"
                            ):
                                adapters[name] = (
                                    "correctness snapshots require audited FP32 arithmetic"
                                )
                    for order in query_orders(
                        preset, requested, geometry, primitive, metric
                    ):
                        # The saved ID selects the primary measurement. Keep the
                        # original-order guard separately addressable in changed.
                        cid = key
                        if order == "presorted" or (
                            order == "original"
                            and preset in ("mesh", "boundary", "baseline")
                            and geometry in workloads.TRIANGLE_BASELINE
                        ):
                            cid += "-" + order
                        jobs[cid] = (
                            replace(case, order=order),
                            primitive,
                            closed,
                            adapters,
                        )
    if not jobs:
        raise ValueError("no cases matched the selection")
    return jobs


def fixture_key(case):
    point_fixture = (
        case.geometry in workloads.BUILTINS
        and case.workload in workloads.POINT_WORKLOADS
    )
    return (
        case.geometry,
        case.size,
        case.seed if point_fixture else 73,
        case.workload if point_fixture else "gaussian",
    )


def execution_groups(cases):
    """Stream one fixture in draw order, bounding live answers and native scratch."""
    from benchmarks.storage import GROUP_BYTES, batch_bytes

    draws = defaultdict(dict)
    for cid, case in cases.items():
        key = case.batch_size, case.seed, case.workload, case.parameters.get("radius")
        draws[key][cid] = case
    group = {}
    used = 0
    for draw in draws.values():
        for cid, case in draw.items():
            size = batch_bytes(case)
            if group and (case.batch_size >= 1_000_000 or used + size > GROUP_BYTES):
                yield group
                group, used = {}, 0
            if case.batch_size >= 1_000_000:
                yield {cid: case}
            else:
                group[cid] = case
                used += size
    if group:
        yield group


def canonical_plan(suite, *, assets=None):
    return plan(
        SimpleNamespace(
            suite=suite,
            assets=assets,
            params={},
            **dict.fromkeys(
                (
                    "mesh",
                    "size",
                    "query",
                    "workload",
                    "count",
                    "seed",
                    "metric",
                    "order",
                    "adapter",
                )
            ),
        )
    )


def acceptance_scope(scope):
    return {
        cid: entry
        for cid, entry in scope.items()
        if entry["case"]["geometry"] not in workloads.TRIANGLE_BASELINE
        or entry["case"]["batch_size"] in workloads.ACCEPTANCE_BATCH_SIZES
    }
