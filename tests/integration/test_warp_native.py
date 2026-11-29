"""Native build requirements follow their owning query components."""
from dataclasses import dataclass, replace
from importlib.resources import files
from inspect import getclosurevars
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi import bvh
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.robin import prepare_robin
from sengi.bvh.traversal.policy import make_traversal_state
from sengi.bvh.device_tree import DeviceTree
from sengi.geometry.space import Space3
from sengi.metrics.nearest import Euclidean
from sengi.primitives.points.types import PointsData3
from sengi.primitives.points.types import PointItem3
from sengi.primitives.points import Points
from sengi.primitives.segments import Segments
from sengi.primitives.triangles import Triangles
from sengi.queries.classification import bind as bind_classification
from sengi.boundary.classification import ClassificationOps
from sengi.queries.knn import bind as bind_knn
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.radius import RadiusAccumulator
from sengi.queries.radius import bind as bind_radius
from sengi.queries.results import ResultPolicy
from sengi.boundary.robin import RobinOps
from sengi.queries.robin_radius import bind as bind_robin_radius
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.queries import star_radius
from sengi.warp.device import configure_query_kernel
from sengi.warp.native import NativeHeaders
from tests.primitives.test_warp_external_quad import PlanarQuads, QuadArrays
from tests.support._warp_device import device_payload, run_kernel


def _native_provider(tmp_path, namespace, declaration):
    root = tmp_path / namespace
    root.mkdir()
    helper = root / "helper.h"
    helper.write_text(f"namespace {namespace} {{ CUDA_CALLABLE inline {declaration} }}\n")
    (root / "entry.h").write_text('#pragma once\n#include "helper.h"\n')
    return NativeHeaders((root,), ("entry.h",), (helper,)), helper


def test_builtin_native_requirements_follow_owners():
    root = files("sengi")
    points = bind_nearest(bvh.IndexSpec(Points(2)))
    assert wp.get_module_options(points.kernel.module)["extra_build_options"] is points.build_options
    assert set(map(Path, points.build_options.extra_build_dependencies)) == {
        root / "bvh/traversal/native/traversal.h",
        root / "geometry/native/rays.h",
        root / "geometry/native/box_distance.h",
        root / "geometry/native/rounding.h",
    }
    triangles = bind_nearest(bvh.IndexSpec(Triangles()))
    triangle_headers = set(map(Path, triangles.build_options.extra_build_dependencies))
    assert root / "primitives/triangles/native/triangle_nearest.h" in triangle_headers
    assert root / "primitives/triangles/native/triangle_distance.h" in triangle_headers
    assert root / "primitives/triangles/native/triangle_robin.h" not in triangle_headers


def test_space_header_invalidates_array_and_device_queries(tmp_path):
    headers, helper = _native_provider(tmp_path, "native_space", "int mark() { return 1; }")

    @dataclass(frozen=True)
    class CustomSpace(Space3):
        native: NativeHeaders

    base_headers = Space3().native
    space = CustomSpace(native=NativeHeaders(
        base_headers.include_dirs + headers.include_dirs,
        base_headers.headers + headers.headers,
        base_headers.dependencies + headers.dependencies,
    ))
    primitive = replace(Points(3), space=space)
    index = bvh.build(primitive, primitive.data([[0., 0., 0.]]))

    @wp.struct
    class Result:
        mark: int

    @wp.func_native("return native_space::mark();")
    def mark() -> int: ...

    @wp.func
    def build(query: wp.vec3, item: PointItem3, original: int, point: wp.vec3,
              distance: float) -> Result:
        return Result(mark())

    policy = ResultPolicy(Result, build)

    def bind():
        return bind_nearest(index.spec), bind_nearest(index.spec, result_policy=policy)

    tree, geometry = index.data
    args = [device_payload(DeviceTree, tree, "cpu"), device_payload(PointsData3, geometry, "cpu")]

    def check(array, device, expected):
        for query in (array, device):
            assert helper in query.build_options.extra_build_dependencies
        closest = device.device

        @wp.kernel(module="unique", enable_backward=False)
        def caller(tree: DeviceTree, data: PointsData3, values: wp.array(dtype=int)):
            result, status = wp.static(closest)(wp.vec3(0.), 1., tree, data)
            values[0] = result.mark
            values[1] = status

        values, = run_kernel(caller, 1, args, [(2, int)], queries=(device,), device="cpu")
        np.testing.assert_array_equal(values, [expected, 1])

    array, device = bind()
    cached_array, cached_device = bind()
    assert cached_array is array and cached_device is device
    module_hash = array.kernel.module.get_module_hash()
    check(array, device, 1)

    helper.write_text(helper.read_text().replace("return 1", "return 2"))
    updated_array, updated_device = bind()
    assert updated_array is not array and updated_device is not device
    assert updated_array.kernel.module.get_module_hash() != module_hash
    check(updated_array, updated_device, 2)


def test_configure_query_kernel_replaces_registered_requirements(tmp_path):
    @wp.kernel(module="unique", enable_backward=False)
    def caller():
        pass

    own_header = tmp_path / "caller.h"
    own_header.write_text("#pragma once\n")
    own = wp.ModuleBuildOptions(extra_cpu_include_dirs=(tmp_path,),
                                extra_cuda_include_dirs=(tmp_path,),
                                extra_cpu_preamble="#define CALLER_CPU 1\n",
                                extra_cuda_preamble="#define CALLER_CUDA 1\n",
                                extra_build_dependencies=(own_header,))
    wp.set_module_options({"extra_build_options": own, "enable_backward": False}, module=caller.module)
    triangles = bind_nearest(bvh.IndexSpec(Triangles()))
    points = bind_nearest(bvh.IndexSpec(Points(3)))
    configure_query_kernel(caller, triangles)
    first = wp.get_module_options(caller.module)["extra_build_options"]
    assert set(triangles.build_options.extra_build_dependencies) <= set(first.extra_build_dependencies)

    configure_query_kernel(caller, points)
    options = wp.get_module_options(caller.module)
    assert options["enable_backward"] is False
    updated = options["extra_build_options"]
    expected = own.merged(points.build_options)
    assert updated.extra_build_dependencies == expected.extra_build_dependencies
    assert updated.extra_cpu_include_dirs == expected.extra_cpu_include_dirs
    assert updated.extra_cuda_include_dirs == expected.extra_cuda_include_dirs
    assert updated.extra_cpu_preamble == expected.extra_cpu_preamble
    assert updated.extra_cuda_preamble == expected.extra_cuda_preamble


def _open_boundary(dimension):
    if dimension == 2:
        primitive = Segments(2)
        source = primitive.indexed([[0., 0.], [2., 0.]], [[0, 1]])
    else:
        primitive = Triangles()
        source = primitive.indexed([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]], [[0, 1, 2]])
    index = bvh.build(primitive, source)
    return index, prepare_boundary(index, source)


@pytest.mark.parametrize("dimension", [2, 3])
def test_silhouette_reloads_metric_header_in_both_entry_points(tmp_path, dimension):
    index, boundary = _open_boundary(dimension)
    metric_headers, metric_helper = _native_provider(
        tmp_path, "silhouette_metric", "float scale() { return 1.0f; }")
    ops_headers, ops_helper = _native_provider(
        tmp_path, "silhouette_ops", "float scale() { return 2.0f; }")

    @wp.func_native("return silhouette_metric::scale() * silhouette_ops::scale();")
    def scale() -> float: ...

    @wp.func
    def to_score(distance: float):
        normalized = distance / scale()
        return normalized * normalized

    @wp.func
    def to_distance(score: float):
        return wp.sqrt(score) * scale()

    @dataclass(frozen=True)
    class Metric:
        native: NativeHeaders

        def bind(self, primitive):
            return replace(Euclidean().bind(primitive), native=ops_headers,
                           to_score=to_score, to_distance=to_distance)

    metric = Metric(metric_headers)
    bound = bind_silhouette(index.spec, metric)
    headers = {path for helper in (metric_helper, ops_helper)
               for path in (helper, helper.with_name("entry.h"))}
    assert headers <= set(bound.build_options.extra_build_dependencies)
    assert headers <= set(bound.query.build_options.extra_build_dependencies)
    assert headers <= set(wp.get_module_options(bound.query.kernel.module)[
        "extra_build_options"].extra_build_dependencies)

    Vec = index.spec.primitive.space.point_type
    Meta = bound.query.primitive.data_type
    point = (0., 1.) if dimension == 2 else (0., 0., 1.)
    args = [device_payload(DeviceTree, index.data.tree, "cpu"),
            device_payload(Meta, boundary.silhouette, "cpu"), Vec(*point)]

    def check(query, expected):
        _, value, _, status = jax.jit(query)(boundary, jnp.asarray(point), 8.)
        np.testing.assert_array_equal([value, status], [expected, 1])
        closest = query.device

        @wp.kernel(module="unique", enable_backward=False)
        def caller(tree: DeviceTree, meta: Meta, query: Vec, distance: wp.array(dtype=float),
                   status: wp.array(dtype=int)):
            point, value, index, valid = wp.static(closest)(query, 8., tree, meta)
            distance[0] = value
            status[0] = valid

        value, status = run_kernel(caller, 1, args, [(1, float), (1, int)],
                                   queries=(query,), device="cpu")
        np.testing.assert_array_equal([value[0], status[0]], [expected, 1])

    check(bound, 2.)
    metric_helper.write_text(metric_helper.read_text().replace("return 1.0f", "return 2.0f"))
    updated = bind_silhouette(index.spec, metric)
    assert updated is not bound
    assert updated.query is not bound.query
    check(updated, 4.)


def test_robin_reloads_metric_and_policy_headers(tmp_path):
    index, boundary = _open_boundary(2)
    metric_headers, metric_helper = _native_provider(
        tmp_path, "robin_metric", "float radius() { return 0.25f; }")
    policy_headers, policy_helper = _native_provider(
        tmp_path, "robin_policy", "float scale() { return 1.0f; }")
    Item = index.spec.primitive.item_type

    @wp.func
    def node(query: wp.vec2, lower: wp.vec3, upper: wp.vec3, coefficients: wp.vec2):
        return 0.0

    @wp.func_native("return robin_metric::radius() * robin_policy::scale();")
    def leaf(query: wp.vec2, item: Item, coefficient: float) -> float: ...

    @wp.func
    def feature(query: wp.vec2, a: wp.vec3, b: wp.vec3, n0: wp.vec3, n1: wp.vec3):
        return wp.inf

    @dataclass(frozen=True)
    class Metric:
        native: NativeHeaders

        def bind(self, primitive):
            return Euclidean().bind(primitive)

    @dataclass(frozen=True)
    class Policy:
        native: NativeHeaders

        def bind(self, primitive, metric):
            return RobinOps(wp.vec2, (2,), metric.bind(primitive).valid, node, leaf, feature)

    metric, policy = Metric(metric_headers), Policy(policy_headers)
    metadata = prepare_robin(boundary, 1.)

    def bind():
        return bind_robin_radius(index.spec, policy, metric)

    def check(query, expected):
        assert {metric_helper, policy_helper} <= set(query.build_options.extra_build_dependencies)
        np.testing.assert_array_equal(jax.jit(query)(metadata, jnp.array([0., 1.]), 2.), [expected, 1])

    bound = bind()
    assert bind() is bound
    check(bound, .25)
    metric_helper.write_text(metric_helper.read_text().replace("0.25f", "0.5f"))
    updated = bind()
    assert updated is not bound
    check(updated, .5)
    policy_helper.write_text(policy_helper.read_text().replace("1.0f", "2.0f"))
    rebound = bind()
    assert rebound is not updated
    assert bind() is rebound
    check(rebound, 1.)


def test_star_radius_reuses_cache_key_after_header_edit(tmp_path):
    spec = bvh.IndexSpec(Segments(2))
    adapter = spec.primitive.boundary_adapter
    builtin_predicate = adapter.predicate
    headers, helper = _native_provider(tmp_path, "star_predicate", "bool enabled() { return true; }")

    @dataclass(frozen=True)
    class Predicate:
        native: NativeHeaders

        def bind(self, primitive, ops):
            return builtin_predicate.bind(primitive, ops)

    adapter = replace(adapter, predicate=Predicate(headers))
    bound = star_radius.bind(spec, adapter=adapter)
    assert star_radius.bind(spec, adapter=adapter) is bound
    assert helper in bound.build_options.extra_build_dependencies
    cache = getclosurevars(star_radius._make_star_radius).nonlocals["cache"]
    keys = set(cache)

    helper.write_text(helper.read_text().replace("true", "false"))
    updated = star_radius.bind(spec, adapter=adapter)
    assert updated is not bound
    assert updated.silhouette is not bound.silhouette
    assert star_radius.bind(spec, adapter=adapter) is updated
    assert set(cache) == keys
    assert all(bound.silhouette not in args for args, _ in cache)


def test_native_result_and_boundary_policies_compose(tmp_path):
    declaration = "int value() { return 1; }"
    result_headers, result_helper = _native_provider(tmp_path, "result_provider", declaration)
    boundary_headers, boundary_helper = _native_provider(tmp_path, "boundary_provider", declaration)

    @wp.struct
    class Result:
        mark: int

    @wp.struct
    class Meta:
        enabled: wp.array(dtype=bool)

    @wp.func_native("return result_provider::value();")
    def mark() -> int: ...

    @wp.func_native("return boundary_provider::value();")
    def event(point: wp.vec3, data: PointsData3, slot: int, original: int, meta: Meta) -> int: ...

    @wp.func_native("return caller_tag::apply(value);")
    def tag(value: int) -> int: ...

    @wp.func
    def build(query: wp.vec3, item: PointItem3, original: int, point: wp.vec3,
              distance: float) -> Result:
        return Result(mark())

    @wp.func
    def valid(meta: Meta):
        return meta.enabled[0]

    result = ResultPolicy(Result, build, native=result_headers)
    classify = ClassificationOps(Meta, valid, event, native=boundary_headers)
    primitive = Points(3)
    index = bvh.build(primitive, primitive.data([[0., 0., 0.]]))
    tree, data = index.data
    with patch.object(wp, "kernel", side_effect=AssertionError("device-only binding created a Warp kernel")):
        selected = bind_nearest(index.spec, result_policy=result)
        selected_knn = bind_knn(index.spec, 4, result_policy=result)
    assert not hasattr(selected, "kernel")
    assert not hasattr(selected_knn, "kernel")
    assert bind_nearest(index.spec, result_policy=result) is selected
    assert bind_knn(index.spec, 4, result_policy=result) is selected_knn
    result_dependencies = {result_helper, result_helper.with_name("entry.h")}
    assert result_dependencies <= set(selected.build_options.extra_build_dependencies)
    knn_dependencies = set(selected_knn.build_options.extra_build_dependencies)
    assert result_dependencies | {files("sengi") / "queries/native/knn_candidates.h"} <= knn_dependencies
    classified = bind_classification(index.spec, classify)
    near, boundary = selected.device, classified.device

    @wp.kernel(module="unique", enable_backward=False)
    def caller(tree: DeviceTree, data: PointsData3, meta: Meta, values: wp.array(dtype=int)):
        point = wp.vec3(0.)
        result, _ = wp.static(near)(point, 1., tree, data)
        sign, _ = wp.static(boundary)(point, tree, data, meta)
        values[0] = tag(result.mark)
        values[1] = int(sign)

    result_entry = result_helper.with_name("entry.h")
    preamble = (f'#if 0\n#include "{result_entry.as_posix()}"\n#endif\n'
                "namespace caller_tag {\nCUDA_CALLABLE inline int apply(int x) {\n    return x + 3;\n}\n}\n")
    wp.set_module_options({"extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=preamble)},
                          module=caller.module)
    meta = Meta()
    meta.enabled = wp.array([True], dtype=bool, device="cpu")
    args = [device_payload(DeviceTree, tree, "cpu"), device_payload(PointsData3, data, "cpu"), meta]

    def run(selected, classified):
        return run_kernel(caller, 1, args, [(2, int)], queries=(selected, classified), device="cpu")[0]

    np.testing.assert_array_equal(run(selected, classified), [4, -1])
    configured = wp.get_module_options(caller.module)["extra_build_options"]
    assert configured.extra_cpu_preamble.startswith(preamble)
    assert set(configured.extra_build_dependencies) >= {result_helper, boundary_helper}
    classification_hash = classified.kernel.module.get_module_hash()
    caller_hash = caller.module.get_module_hash()

    result_helper.write_text(result_helper.read_text().replace("return 1", "return 2"))
    boundary_helper.write_text(boundary_helper.read_text().replace("return 1", "return 2"))
    updated_selected = bind_nearest(index.spec, result_policy=result)
    updated_classified = bind_classification(index.spec, classify)
    assert updated_selected is not selected
    assert bind_nearest(index.spec, result_policy=result) is updated_selected
    assert bind_knn(index.spec, 4, result_policy=result) is not selected_knn
    assert updated_classified.kernel.module.get_module_hash() != classification_hash
    np.testing.assert_array_equal(run(updated_selected, updated_classified), [5, 0])
    assert caller.module.get_module_hash() != caller_hash


@pytest.mark.parametrize(("primitive_name", "device_name"), [
    ("triangles", "cpu"), ("triangles", "cuda:0"), ("quads", "cuda:0"),
    ("points2", "cuda:0"), ("segments2", "cuda:0"),
])
def test_native_radius_reduction_reloads_transitive_header(tmp_path, primitive_name, device_name):
    if device_name == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    if primitive_name == "triangles":
        primitive = Triangles()
        face = np.array([[1., 0., 0.], [1., 1., 0.], [1., 0., 1.]], dtype=np.float32)
        raw = primitive.indexed(np.vstack((face, -face)), np.arange(6).reshape(2, 3))
    elif primitive_name == "quads":
        primitive = PlanarQuads()
        face = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., 1.], [1., 0., 1.]], dtype=np.float32)
        raw = QuadArrays(np.vstack((face, -face)), np.arange(8, dtype=np.int32).reshape(2, 4))
    elif primitive_name == "points2":
        primitive = Points(2)
        raw = primitive.data([[1., 0.], [-1., 0.]])
    else:
        primitive = Segments(2)
        raw = primitive.data([[1., 0.], [-1., 0.]], [[1., 1.], [-1., -1.]])
    index = bvh.build(primitive, raw)
    Vec, Item, Geometry = primitive.space.point_type, primitive.item_type, primitive.data_type
    item_bounds = primitive.bounds_of_item

    metric_headers, metric_helper = _native_provider(
        tmp_path, "radius_metric", "float score(float cap) { return cap * cap; }")
    ops_headers, ops_helper = _native_provider(
        tmp_path, "radius_ops", "float scale() { return 1.0f; }")
    predicate_headers, predicate_helper = _native_provider(
        tmp_path, "radius_predicate", "bool accepts(float x) { return x >= 0.0f; }")
    accumulator_headers, accumulator_helper = _native_provider(
        tmp_path, "radius_accumulator", "int contribution() { return 3; }")

    @wp.func_native("return radius_metric::score(cap) * radius_ops::scale();")
    def to_score(cap: float) -> float: ...

    @wp.func_native("return radius_predicate::accepts(x);")
    def accepts(x: float) -> bool: ...

    @wp.func_native("return radius_accumulator::contribution();")
    def contribution() -> int: ...

    @dataclass(frozen=True)
    class Metric:
        native: NativeHeaders

        def bind(self, primitive):
            return replace(Euclidean().bind(primitive), to_score=to_score, native=ops_headers)

    @dataclass(frozen=True)
    class Predicate:
        native: NativeHeaders

        def bind(self, primitive, ops):
            return accept_item

    @wp.func
    def accept_item(query: Vec, item: Item) -> bool:
        lo, hi = wp.static(item_bounds)(item)
        return accepts(lo[0])

    State = make_traversal_state("NativeRadiusState", {"matched": wp.bool, "total": wp.int32})

    @wp.struct
    class Result:
        total: int

    @wp.func
    def initialize(query: Vec, limit: float) -> State:
        return State()

    @wp.func
    def update(query: Vec, item: Item, point: Vec, score: float, index: int, state: wp.ref[State]):
        state.total += contribution()

    @wp.func
    def finish(state: State) -> Result:
        return Result(state.total)

    metric = Metric(metric_headers)
    predicate = Predicate(predicate_headers)
    accumulator = RadiusAccumulator(State, initialize, update, finish, native=accumulator_headers)

    def bind():
        return bind_radius(index.spec, metric, predicate=predicate, mode="accumulate", accumulator=accumulator)

    with patch.object(wp, "kernel", side_effect=AssertionError("device-only binding created a Warp kernel")):
        reduction = bind()
    assert not hasattr(reduction, "kernel")
    assert bind() is reduction
    requirements = reduction.build_options
    dependencies = set(map(Path, requirements.extra_build_dependencies))
    headers = (metric_helper, ops_helper, predicate_helper, accumulator_helper)
    assert {path for helper in headers for path in (helper, helper.with_name("entry.h"))} <= dependencies
    if primitive_name == "triangles":
        native = files("sengi") / "primitives/triangles/native"
        assert {native / "triangle_nearest.h", native / "triangle_distance.h"} <= dependencies

    reduce = reduction.device

    @wp.kernel(module="unique", enable_backward=False)
    def caller(tree: DeviceTree, geometry: Geometry, values: wp.array(dtype=int)):
        result, status = wp.static(reduce)(Vec(0.), 1., tree, geometry)
        values[0] = result.total
        values[1] = status

    tree, data = index.data
    args = [device_payload(DeviceTree, tree, device_name), device_payload(Geometry, data, device_name)]

    def run(query):
        return run_kernel(caller, 1, args, [(2, int)], queries=(query,), device=device_name)[0]

    np.testing.assert_array_equal(run(reduction), [3, 1])
    caller_hash = caller.module.get_module_hash()
    accumulator_helper.write_text(accumulator_helper.read_text().replace("return 3", "return 7"))
    updated = bind()
    assert updated is not reduction
    assert bind() is updated
    np.testing.assert_array_equal(run(updated), [7, 1])
    assert caller.module.get_module_hash() != caller_hash
