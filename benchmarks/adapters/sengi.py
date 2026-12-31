"""Sengi query bindings over indexes and Warp arrays resident on the target device."""

from sengi.util.precision import Arithmetic, CFP32, FP32
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

import jax
import numpy as np
import warp as wp

from benchmarks.cases import CATALOG
from sengi import bvh
from sengi.queries.region import RegionDevicePrimitive
from sengi.queries.domain import RayDevicePrimitive, RayIteratorDevicePrimitive
from sengi.boundary.data import BoundaryPreparationPrimitive, SilhouetteFeatureDevicePrimitive
from sengi.boundary.classification import ClassificationDevicePrimitive
from sengi.boundary.sampling import SamplingDevicePrimitive
from sengi.metrics.robin import RobinGeometryDevicePrimitive
from sengi.boundary.prepare import prepare_boundary as prepare_index_boundary
from sengi.boundary.robin import prepare_robin
from sengi.boundary.sampling import prepare_boundary_sample
from sengi.primitives.silhouette_edges import SilhouetteEdges3
from sengi.bvh import Config
from sengi.bvh.traversal.abi import TRAVERSAL_ABI
from sengi.bvh.traversal.policy import make_traversal_state
from sengi.metrics.nearest import Angular, EndpointDevicePrimitive, Euclidean
from sengi.primitives.triangles.types import TriangleItem3
from sengi.primitives.points import Points2, Points3
from sengi.primitives.segments import Segments2, Segments3
from sengi.primitives.triangles import Triangles3
from sengi.queries import (
    boundary_sample,
    classification,
    knn,
    nearest,
    overlap,
    radius,
    rays,
    region,
    region_classify,
    robin_radius,
    silhouette,
    star_radius,
)
from sengi.queries.results import ResultPolicy
from sengi.warp.launch import ArrayQuery, bind_query, cache_query, struct_arrays

from . import sah_cache
from benchmarks.timing import bind_kernel, dtypes, measure

@wp.func
def _squared_units(value: float):
    return value


@dataclass(frozen=True)
class _SquaredEuclidean(Euclidean):
    """Use the point kNN benchmark's squared caps and scores."""

    def bind(self, primitive, arithmetic: Arithmetic):
        ops = super().bind(primitive, arithmetic)
        return replace(ops, to_score=_squared_units, to_distance=_squared_units)


PRIMITIVES = {
    "points2": Points2(),
    "points3": Points3(),
    "segments2": Segments2(),
    "segments3": Segments3(),
    "triangles": Triangles3(),
    "edges": SilhouetteEdges3(),
}
METRICS = {"euclidean": Euclidean(), "angular": Angular()}
_POINT_KNN_METRIC = _SquaredEuclidean()
RAY_MODES = {
    "first_hit": "first",
    "any_hit": "any",
    "count_hits": "count",
    "all_hits": "all",
}
FEATURE_MODES = frozenset(("closest_silhouette", "star_radius", "robin_radius"))
BOUNDARY_MODES = FEATURE_MODES | {"classify_point", "classify_box", "sample_boundary"}
_BLOCK_DIMS = {
    "closest_point": 64,
    "nearest_selected": 64,
    "knn": 64,
    "radius_any": 64,
    "radius_count": 64,
    "radius_accumulate": 64,
    "aabb_overlap": 256,
    "region_any": 256,
    "region_count": 256,
    "classify_box": 128,
    "classify_point": 128,
    "closest_silhouette": 64,
    "star_radius": 64,
    "robin_radius": 64,
    "sample_boundary": 256,
    "first_hit": 128,
    "any_hit": 128,
    "count_hits": 128,
    "all_hits": 128,
}


def prepare(geometry, *, builder="sah", leaf_size=4, metadata=None):
    start = perf_counter()
    primitive = PRIMITIVES[geometry.primitive]
    arrays = geometry.arrays
    if geometry.primitive == "triangles":
        source = primitive.indexed(arrays["vertices"], arrays["faces"])
    elif "indices" in arrays:
        source = primitive.indexed(arrays["vertices"], arrays["indices"])
    elif geometry.primitive.startswith("points"):
        source = primitive.data(arrays["points"])
    elif geometry.primitive == "edges":
        source = primitive.data(
            arrays["starts"], arrays["ends"], arrays["normal0"], arrays["normal1"]
        )
    else:
        source = primitive.data(arrays["starts"], arrays["ends"])
    config = Config(leaf_size_threshold=leaf_size)
    if builder == "sah" and geometry.primitive in ("triangles", "points2", "points3"):
        index, cache_status = sah_cache.cached_index(primitive, source, config)
    else:
        index = bvh.build(primitive, source, config=config, builder=builder)
        cache_status = None
    if metadata is not None:
        jax.block_until_ready(index.data)
        elapsed_ms = (perf_counter() - start) * 1000
        if cache_status == "hit":
            metadata["index_load_ms"] = elapsed_ms
            metadata["build_scope"] = "cached SAH tree load, geometry packing and transfers"
        else:
            metadata["build_ms"] = elapsed_ms
            metadata["build_scope"] = "index from host geometry, including transfers and any cold JAX compilation"
            if cache_status == "miss":
                metadata["build_scope"] += " and cache write"
        if cache_status:
            metadata["sah_cache"] = cache_status
    return index, source


def index_digest(index):
    """Fingerprint the resident tree and packed primitive data used by queries."""
    from benchmarks.results import array_digest

    return array_digest({
        str(slot): array for slot, array in enumerate(jax.tree.leaves(index.data))
    })


def prepare_boundary(index, source, modes):
    if modes & BOUNDARY_MODES:
        return prepare_index_boundary(
            index, source, silhouettes=bool(modes & FEATURE_MODES)
        )
    return None


def support(case, primitive, closed):
    query = case.query
    if query not in _BLOCK_DIMS or primitive not in PRIMITIVES:
        return "no Sengi binding for this query and primitive"
    spec = PRIMITIVES[primitive]
    if case.metric == "angular":
        if query not in {"closest_point", "closest_silhouette"}:
            return "the benchmark has no angular binding for this query"
        if query == "closest_point" and not isinstance(spec, EndpointDevicePrimitive):
            return "angular nearest requires point or segment geometry"
    if query in RAY_MODES and not isinstance(spec, (RayDevicePrimitive, RayIteratorDevicePrimitive)):
        return "primitive has no ray intersection"
    if query in BOUNDARY_MODES:
        if not isinstance(spec, BoundaryPreparationPrimitive):
            return "primitive has no boundary preparation"
        if query in FEATURE_MODES and not isinstance(spec, SilhouetteFeatureDevicePrimitive):
            return "primitive has no silhouette features"
        if query in ("classify_point", "classify_box") and not isinstance(spec, ClassificationDevicePrimitive):
            return "primitive has no classification operation"
        if query == "classify_box" and not isinstance(spec, RegionDevicePrimitive):
            return "primitive has no exact region intersection"
        if query == "sample_boundary" and not isinstance(spec, SamplingDevicePrimitive):
            return "primitive has no sampling measure"
        if query == "robin_radius" and not isinstance(spec, RobinGeometryDevicePrimitive):
            return "primitive has no Robin geometry"
    if query in ("classify_point", "classify_box") and not closed:
        return "classification requires a closed boundary"
    if query.startswith("region_") and not isinstance(spec, RegionDevicePrimitive):
        return "primitive has no exact region intersection"
    if query == "nearest_selected" and spec.space.point_shape != (3,):
        return "the representative selected result uses a 3D point"
    if query == "radius_accumulate" and primitive != "triangles":
        return "the representative weighted accumulator uses triangle face IDs"
    if query == "knn":
        try:
            knn.validate_batch_size(case.batch_size, case.parameters.get("k", 4))
        except ValueError as exc:
            return str(exc)
    return None


@wp.struct
class Selected:
    point: wp.vec3
    distance: float
    id: int


@wp.func
def _selected(query: wp.vec3, item: Any, index: int, point: wp.vec3, distance: float):
    return Selected(point, distance, index)


WeightState = make_traversal_state(
    "BenchmarkWeightState", {"matched": wp.bool, "total": wp.float32}
)


@wp.func
def _weight_init(query: wp.vec3, cap: float):
    return WeightState()


@wp.func
def _weight_update(
    query: wp.vec3,
    item: TriangleItem3,
    point: wp.vec3,
    score: float,
    index: int,
    state: wp.ref[WeightState],
):
    state.total += float(index % 13 + 1)


@wp.func
def _weight_finish(state: WeightState):
    return state.total


def bound_query(case, spec, block_dim=None, *, arithmetic=FP32):
    query, params = case.query, case.parameters
    block = block_dim or _BLOCK_DIMS[query]
    metric = METRICS[case.metric]
    if query == "closest_point":
        return nearest.bind(
            spec, metric, arithmetic=arithmetic, block_dim=block,
            group_leaves=params.get("group_leaves"),
        )
    if query == "nearest_selected":
        return nearest.bind(
            spec,
            metric,
            arithmetic=arithmetic, block_dim=block,
            result_policy=ResultPolicy(Selected, _selected),
        )
    if query == "knn":
        kwargs = {}
        if case.metric == "euclidean" and spec.primitive in (PRIMITIVES["points2"], PRIMITIVES["points3"]):
            metric = _POINT_KNN_METRIC
        for key in ("cache_bounds", "packed_nodes", "group_leaves"):
            if key in params:
                kwargs[key] = params[key]
        return knn.bind(spec, params.get("k", 4), metric, arithmetic=arithmetic, block_dim=block, **kwargs)
    if query in RAY_MODES:
        return rays.bind(spec, RAY_MODES[query], arithmetic=arithmetic, block_dim=block)
    if query == "radius_accumulate":
        accumulator = radius.RadiusAccumulator(
            WeightState, _weight_init, _weight_update, _weight_finish
        )
        return radius.bind(
            spec, metric, mode="accumulate", accumulator=accumulator, arithmetic=arithmetic, block_dim=block
        )
    if query in ("radius_any", "radius_count"):
        return radius.bind(spec, metric, mode=query.split("_")[1], arithmetic=arithmetic, block_dim=block)
    if query in ("region_any", "region_count"):
        return region.bind(
            spec,
            mode=query.split("_")[1],
            arithmetic=arithmetic, block_dim=block,
            count_limit=params.get("count_limit"),
        )
    if query == "closest_silhouette":
        return silhouette.bind(spec, metric, arithmetic=arithmetic, block_dim=block)
    binder = {
        "aabb_overlap": overlap.bind,
        "classify_point": classification.bind,
        "classify_box": region_classify.bind,
        "star_radius": star_radius.bind,
        "sample_boundary": boundary_sample.bind,
        "robin_radius": robin_radius.bind,
    }[query]
    return binder(spec, arithmetic=arithmetic, block_dim=block)


@cache_query
def _composed_kernel(call, geometry, query, point_type, result_type, arithmetic):
    fn = call.device
    inputs = [("points", wp.array(dtype=point_type)), ("caps", wp.array(dtype=float))]
    outputs = [("values", wp.array(dtype=result_type)), ("statuses", wp.array(dtype=int))]
    if query == "nearest_selected":
        body = [
            "value, status = wp.static(fn)(read_points(points, i), read_caps(caps, i), tree, geometry)",
            "store_array(values, i, value)",
            "store_array(statuses, i, status)",
        ]
    else:
        body = [
            "value, status = wp.static(fn)(points[i], caps[i], tree, geometry)",
            "values[i] = value",
            "statuses[i] = status",
        ]
    return bind_query(
        ArrayQuery,
        f"benchmark_{query}",
        geometry,
        inputs,
        outputs,
        body,
        {"fn": fn},
        call.block_dim,
        device=fn,
        abi=TRAVERSAL_ABI,
        arithmetic=arithmetic,
        native_requirements=(call.build_options,),
    )


def launch_query(case, spec, block_dim=None, *, arithmetic="fp32"):
    """Bind the exact array kernel used by the resident benchmark."""
    policy = {"fp32": FP32, "cfp32": CFP32}[arithmetic]
    call = bound_query(case, spec, block_dim, arithmetic=policy)
    query = case.query
    if query == "closest_silhouette":
        return call.query
    if query == "star_radius":
        feature = call.silhouette.query
        return _composed_kernel(call, feature.primitive, query, feature.ops.query_type, wp.float32, policy)
    if query == "radius_accumulate":
        return _composed_kernel(call, call.primitive, query, call.ops.query_type, wp.float32, policy)
    if query == "nearest_selected":
        return _composed_kernel(call, call.primitive, query, call.ops.query_type, call.result_policy.result_type, policy)
    return call


def kernel_inputs(case, index, inputs, *, block_dim=None, boundary=None, sampling=None, robin=None, arithmetic="fp32"):
    query = case.query
    call = launch_query(case, index.spec, block_dim, arithmetic=arithmetic)
    tree, geometry = index.data
    metadata, shapes = (), None
    values = [
        inputs["queries" if key == "points" and case.metric == "angular" else key]
        for key in CATALOG[query].inputs
    ]
    if query in ("all_hits", "knn"):
        n = len(values[0])
        if query == "all_hits":
            width = case.parameters.get(
                "max_hits", 4 if case.workload == "builtin" else 16
            )
        else:
            width = case.parameters.get("k", 4)
        shapes = ((n, width), (n, width), (n,), (n,))
    if query == "closest_silhouette":
        geometry = boundary.silhouette
        tree = replace(
            tree,
            node_leaf_offset=geometry.node_feature_offset,
            node_leaf_count=geometry.node_feature_count,
            prim_ids=geometry.feature_refs,
        )
    elif query == "star_radius":
        geometry = boundary.silhouette
    elif query in ("classify_point", "classify_box"):
        metadata = (boundary.core,)
    elif query == "sample_boundary":
        metadata = (sampling,)
    elif query == "robin_radius":
        metadata = (robin.core, robin.silhouette, robin.coefficients)
    flat = [
        *values,
        *struct_arrays(tree, call.tree_type),
        *struct_arrays(geometry, call.primitive.data_type),
        *(
            array
            for group, schema in zip(metadata, call.group_types, strict=True)
            for array in struct_arrays(group, schema)
        ),
    ]
    return call, flat, shapes


def execute(geometry, jobs, options, *, launches=None, record_clocks=False, record_index=False):
    if not jobs:
        return
    device = wp.get_device(options.device)
    jax_device = wp.device_to_jax(device)
    with wp.ScopedDevice(device), jax.default_device(jax_device):
        preparation = {}
        index, source = prepare(
            geometry, builder=options.builder, leaf_size=options.leaf_size, metadata=preparation
        )
        if record_index:
            preparation["index_sha256"] = index_digest(index)
        modes = {job.case.query for job in jobs}
        start = perf_counter()
        boundary = prepare_boundary(index, source, modes)
        sampling = (
            prepare_boundary_sample(index.spec, boundary) if "sample_boundary" in modes else None
        )
        robins = {
            mu: prepare_robin(boundary, mu)
            for mu in {
                job.case.parameters.get("robin_coefficient", 1.0)
                for job in jobs
                if job.case.query == "robin_radius"
            }
        }
        jax.block_until_ready((boundary, sampling, robins))
        boundary_ms = (perf_counter() - start) * 1000 if boundary is not None else None
        for job in jobs:
            case = job.case
            robin = robins.get(case.parameters.get("robin_coefficient", 1.0))
            call, inputs, shapes = kernel_inputs(
                case, index, job.inputs, block_dim=options.block_dim, boundary=boundary, sampling=sampling, robin=robin,
                arithmetic=options.arithmetic,
            )
            launch = bind_kernel(
                call.kernel, call.kernel_arguments, inputs, case.batch_size, device, call.block_dim, shapes
            )
            count = options.launches if launches is None else launches.get(job.key)
            arrays, samples, timing = measure(
                launch, replace(options, launches=count or options.launches),
                order=case.order, input_names=CATALOG[case.query].inputs,
                estimate_launches=count is None, record_clocks=record_clocks,
            )
            if case.query == "nearest_selected":
                selected, status = arrays
                arrays = (
                    selected["point"],
                    np.where(status == 1, selected["distance"], np.inf),
                    np.where(status == 1, selected["id"], -1),
                    status,
                )
            outputs = dict(zip(CATALOG[case.query].outputs, arrays, strict=True))
            metadata = dict(
                timing,
                **preparation,
                builder=options.builder,
                jax_device_id=jax_device.id,
                leaf_size=options.leaf_size,
                arithmetic=options.arithmetic,
                precision={
                    "input": dtypes(job.inputs),
                    "output": dtypes(outputs),
                    "internal": options.arithmetic,
                },
            )
            if case.query in BOUNDARY_MODES and boundary_ms is not None:
                metadata["boundary_ms"] = boundary_ms
            if case.query == "radius_accumulate":
                metadata["composition"] = "radius accumulator summing face_id % 13 + 1"
            yield job, outputs, samples, metadata
