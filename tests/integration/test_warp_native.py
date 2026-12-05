"""Native build requirements follow their owning query components."""
from sengi.util.precision import Arithmetic, CFP32, FP32
from dataclasses import dataclass, field, is_dataclass, replace
import gc
from importlib.resources import files
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch
from typing import NamedTuple
from weakref import ref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi import bvh
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.robin import prepare_robin
from sengi.bvh.traversal.abi import TRAVERSAL_ABI
from sengi.bvh.traversal.policy import make_traversal_state
from sengi.bvh.device_tree import DeviceTree
from sengi.warp.contracts import struct_fields, warp_struct
from sengi.geometry.space import Space2, Space3
from sengi.metrics.nearest import Angular, Euclidean, EuclideanRobinPrimitiveSpec, PredicateContext, Silhouette, projected_euclidean
from sengi.primitives.points.types import PointsData3
from sengi.primitives.points.types import PointItem3
from sengi.primitives.discs import Discs2
from sengi.primitives.points import Points2, Points3
from sengi.primitives.segments import Segments2, Segments3
from sengi.primitives.silhouette_edges import SilhouetteEdges3
from sengi.primitives.triangles import Triangles3
from sengi.primitives.planar_quads import PlanarQuads3
from sengi.queries.boundary_sample import bind as bind_boundary_sample
from sengi.queries.classification import bind as bind_classification
from sengi.boundary.classification import ClassificationOps
from sengi.queries.knn import bind as bind_knn
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.radius import RadiusAccumulator
from sengi.queries.radius import bind as bind_radius
from sengi.queries.results import ResultPolicy
from sengi.metrics.robin import (
    CoarseNode, CoefficientMeta, ConvertedScores, DataNode, FusedNode, GeometryFeature, ItemLeaf,
    RobinOps, bind_euclidean_robin,
)
from sengi.boundary.data import BoundaryCore, PredicateFeatures, SilhouetteMeta
from sengi.boundary.indexed import INDEXED_CONE, INDEXED_FEATURE_SCHEMA, VertexFeatures, feature_points
from sengi.queries.robin_radius import bind as bind_robin_radius
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.queries import star_radius
from sengi.warp.device import configure_query_kernel
from sengi.util.headers import NativeHeaderProvider, NativeHeaders, merge_native_headers, native_record_providers, resolve_native_headers
from tests.primitives.foreign_quad import NativeQuads, PlanarQuads, QuadArrays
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
    points = bind_nearest(bvh.IndexSpec(Points2()))
    assert wp.get_module_options(points.kernel.module)["extra_build_options"] is points.build_options
    assert set(map(Path, points.build_options.extra_build_dependencies)) == {
        root / "bvh/traversal/native/traversal.h",
        root / "geometry/native/rays.h",
        root / "geometry/native/box_distance.h",
        root / "geometry/native/space.h",
        root / "geometry/native/rounding.h",
        root / "geometry/native/scalars.h",
        root / "util/native/morton.h",
        *map(Path, FP32.native.to_build_options().extra_build_dependencies),
    }
    triangles = bind_nearest(bvh.IndexSpec(Triangles3()))
    triangle_headers = set(map(Path, triangles.build_options.extra_build_dependencies))
    assert root / "primitives/triangles/native/triangle_nearest.h" in triangle_headers
    assert root / "primitives/triangles/native/triangle_distance.h" in triangle_headers
    assert root / "primitives/triangles/native/triangle_robin.h" not in triangle_headers


def test_native_header_merge_is_idempotent_and_associative(tmp_path):
    a, _ = _native_provider(tmp_path, "first", "int value() { return 1; }")
    b, _ = _native_provider(tmp_path, "second", "int value() { return 2; }")
    c, _ = _native_provider(tmp_path, "third", "int value() { return 3; }")
    ab = a.merged(b)
    abc = a.merged(b, c)
    assert ab.merged(a) == ab
    assert ab.merged(ab) == ab
    assert a.merged(b.merged(c)) == abc
    assert tuple(abc.to_build_options().extra_cuda_include_dirs) == (*a.include_dirs, *b.include_dirs, *c.include_dirs)


@pytest.mark.parametrize("invalid", [object(), []])
def test_header_merge_and_projected_euclidean_reject_invalid_native(invalid):
    headers = Space2().native
    primitive = Points2()
    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        headers.merged(invalid)
    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        merge_native_headers(invalid, headers)
    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        projected_euclidean(primitive.space, primitive.data_type, primitive.load, primitive.load, native=invalid)


def _included_source(options):
    preamble = options.extra_cuda_preamble
    include = re.compile(r'^\s*#\s*include\s*([<"])([^">]+)[">]', re.MULTILINE)
    paths = set()
    sources = [preamble]

    def follow(source, parent=None):
        for quote, name in include.findall(source):
            dirs = tuple(map(Path, options.extra_cuda_include_dirs))
            if quote == '"' and parent is not None:
                dirs = (parent, *dirs)
            candidates = (Path(name),) if Path(name).is_absolute() else (directory / name for directory in dirs)
            path = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
            if path is not None and path not in paths:
                paths.add(path)
                content = path.read_text()
                sources.append(content)
                follow(content, path.parent)

    follow(preamble)
    return "\n".join(sources)


def _audit_native_symbols(record, callbacks, query_type=None, item_type=None):
    from warp._src.context import Module, ModuleBuilder
    from warp._src.types import type_is_generic

    module = Module("native_record_audit", None)
    builder = ModuleBuilder(module, module.options | {"output_arch": None})
    for callback in callbacks:
        if any(type_is_generic(arg) for arg in callback.input_types.values()):
            argument_types = {"query": query_type, "item": item_type}
            signature = [argument_types[name] if type_is_generic(arg) else arg
                         for name, arg in callback.input_types.items()]
            callback = callback.get_overload(signature, {})
            assert callback is not None
        builder.build_function(callback)
    native = resolve_native_headers(record) if isinstance(record, NativeHeaderProvider) else None
    build = TRAVERSAL_ABI.build_options
    if native is not None:
        build = build.merged(native.to_build_options())
    source = _included_source(build)
    for callback in builder.functions:
        for symbol in re.findall(r"\b(?:bvh|external_quad)::(\w+)", callback.native_snippet or ""):
            assert re.search(rf"\b{symbol}\b", source), (
                f"{type(record).__name__} does not declare the header for {symbol}"
            )


@pytest.mark.parametrize("provider", [
    Segments2().region.specialize(CFP32), Triangles3().region.specialize(CFP32),
    Discs2(), Angular(), Triangles3().robin_geometry.model, PlanarQuads3().robin_geometry.model,
], ids=["segment-region", "triangle-region", "disc", "angular", "triangle-robin", "quad-robin"])
def test_standalone_native_providers_declare_precision_dependencies(provider):
    native = resolve_native_headers(provider)
    assert native is not None
    required = set(CFP32.native.to_build_options().extra_build_dependencies)
    assert required <= set(native.to_build_options().extra_build_dependencies)


def test_point_score_providers_declare_native_space_operations():
    root = Path(str(files("sengi")))
    for primitive in (Points2(), Points3(), Segments2(), Segments3(), Triangles3(), PlanarQuads3()):
        query = bind_nearest(bvh.IndexSpec(primitive), arithmetic=CFP32)
        assert root / "geometry/native/space.h" in query.build_options.extra_build_dependencies


def test_native_symbol_audit_rejects_an_unincluded_dependency(tmp_path):
    dependency = tmp_path / "orphan.h"
    dependency.write_text("namespace bvh { inline int orphan_native_symbol() { return 1; } }")
    entry = tmp_path / "entry.h"
    entry.write_text("#pragma once\n")

    @wp.func_native("return bvh::orphan_native_symbol();")
    def orphan() -> int: ...

    orphan.native = NativeHeaders((tmp_path,), (entry.name,), (dependency,))
    with pytest.raises(AssertionError, match="orphan_native_symbol"):
        _audit_native_symbols(orphan, [orphan])
    entry.write_text('#pragma once\n#include "orphan.h"\n')
    _audit_native_symbols(orphan, [orphan])


def test_builtin_records_declare_the_native_symbols_their_callbacks_emit():
    primitives = (Points2(), Points3(), Segments2(), Segments3(), Triangles3(),
                  SilhouetteEdges3(), PlanarQuads3(), NativeQuads())
    feature_primitives = (Segments2().silhouette_features.feature_spec.primitive,
                          Triangles3().silhouette_features.feature_spec.primitive)
    euclidean, angular = Euclidean(), Angular()
    records = [(INDEXED_CONE, None, None)]
    for primitive in (*primitives, *feature_primitives):
        point, item = primitive.space.point_type, primitive.item_type
        records.append((primitive, point, item))
        ops = bind_nearest(bvh.IndexSpec(primitive)).ops
        records.append((ops, ops.query_type, item))
        if hasattr(primitive, "endpoints"):
            ops = bind_nearest(bvh.IndexSpec(primitive), angular).ops
            records.append((ops, ops.query_type, item))
        if hasattr(primitive, "robin_geometry"):
            spec = bvh.IndexSpec(primitive)
            records.append((bind_robin_radius(spec).ops, point, item))
            records.append((bind_boundary_sample(spec).region, point, item))
            for metric in (euclidean, angular):
                composed = bind_silhouette(spec, metric)
                feature = composed.query.primitive
                ops = composed.query.ops
                records.append((ops, ops.query_type, feature.item_type))
                predicate = Silhouette().bind(feature, PredicateContext(ops.query_type, ops.viewpoint), FP32)
                records.append((predicate, ops.query_type, feature.item_type))

    visited = set()
    while records:
        record, query_type, item_type = records.pop()
        if hasattr(record, "item_type"):
            query_type, item_type = record.space.point_type, record.item_type
        key = (id(record), query_type, item_type)
        if key in visited:
            continue
        visited.add(key)
        if isinstance(record, wp.Function):
            _audit_native_symbols(record, [record], query_type, item_type)
            continue
        callbacks = []
        for name in dir(record):
            if name.startswith("_") or name == "native":
                continue
            value = getattr(record, name)
            if isinstance(value, wp.Function):
                callbacks.append(value)
            else:
                values = value if isinstance(value, tuple) and not isinstance(value, NativeHeaderProvider) else (value,)
                records.extend((child, query_type, item_type) for child in values
                               if not isinstance(child, type)
                               and (is_dataclass(child) or isinstance(child, NativeHeaderProvider)))
        if callbacks:
            _audit_native_symbols(record, callbacks, query_type, item_type)


def test_composed_euclidean_robin_protocol_is_importable():
    def bind_ops(primitive: EuclideanRobinPrimitiveSpec):
        return Euclidean().bind_robin(primitive, FP32)

    assert bind_ops(Triangles3()) is Euclidean().bind_robin(Triangles3(), FP32)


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
    class CustomPoints(Points3):
        @property
        def space(self):
            return space

    primitive = CustomPoints()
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


@pytest.mark.parametrize("edit", ["unchanged", "in_place", "copy"])
def test_configure_query_kernel_replaces_registered_requirements(tmp_path, edit):
    @wp.kernel(module="unique", enable_backward=False)
    def caller():
        pass

    own_header = tmp_path / "caller.h"
    own_header.write_text("#pragma once\n")
    own = wp.ModuleBuildOptions(extra_cpu_include_dirs=(tmp_path,),
                                extra_cuda_include_dirs=(tmp_path,),
                                extra_cpu_preamble="#define CALLER_CPU 1\n",
                                extra_cuda_preamble="#define CALLER_CUDA 1",
                                extra_build_dependencies=(own_header,))
    wp.set_module_options({"extra_build_options": own, "enable_backward": False}, module=caller.module)
    triangles = bind_nearest(bvh.IndexSpec(Triangles3()))
    points = bind_nearest(bvh.IndexSpec(Points3()))
    configure_query_kernel(caller, triangles)
    first = wp.get_module_options(caller.module)["extra_build_options"]
    assert set(triangles.build_options.extra_build_dependencies) <= set(first.extra_build_dependencies)

    if edit != "unchanged":
        extra_dir = tmp_path / "extra"
        extra_dir.mkdir()
        extra_header = extra_dir / "caller_extra.h"
        extra_header.write_text("#pragma once\n")
        extra_preamble = "#define CALLER_EXTRA 2\n"
        changed = first.merged() if edit == "copy" else first
        changed.extra_build_dependencies.append(extra_header)
        changed.extra_cuda_include_dirs.append(extra_dir)
        changed.extra_cpu_include_dirs.remove(tmp_path)
        changed.extra_cuda_preamble = changed.extra_cuda_preamble.rstrip("\n") + "\n" + extra_preamble
        changed.extra_cpu_preamble = changed.extra_cpu_preamble.replace("CALLER_CPU 1", "CALLER_CPU 2")
        wp.set_module_options({"extra_build_options": changed}, module=caller.module)
        own = wp.ModuleBuildOptions(extra_cuda_include_dirs=(tmp_path, extra_dir),
                                    extra_cpu_preamble="#define CALLER_CPU 2\n",
                                    extra_cuda_preamble=own.extra_cuda_preamble + "\n" + extra_preamble,
                                    extra_build_dependencies=(own_header, extra_header))

    configure_query_kernel(caller, points)
    options = wp.get_module_options(caller.module)
    assert options["enable_backward"] is False
    updated = options["extra_build_options"]
    expected = own.merged(points.build_options)
    assert updated.extra_build_dependencies == expected.extra_build_dependencies
    assert updated.extra_cpu_include_dirs == expected.extra_cpu_include_dirs
    assert updated.extra_cuda_include_dirs == expected.extra_cuda_include_dirs
    expected_cuda = expected.extra_cuda_preamble
    if edit != "unchanged":
        expected_cuda = "#define CALLER_CUDA 1\n" + points.build_options.extra_cuda_preamble + extra_preamble
    for actual, wanted in ((updated.extra_cpu_preamble, expected.extra_cpu_preamble),
                           (updated.extra_cuda_preamble, expected_cuda)):
        preamble = "".join(line for line in actual.splitlines(keepends=True)
                           if not line.startswith("// sengi.warp.device "))
        assert preamble.rstrip("\n") == wanted.rstrip("\n")


def test_configure_query_kernel_preserves_caller_preprocessor_block():
    @wp.kernel(module="unique", enable_backward=False)
    def caller(output: wp.array[wp.int32]):
        output[0] = 7

    old = SimpleNamespace(build_options=wp.ModuleBuildOptions(
        extra_cuda_preamble="#if 0\n#define OLD_CONTRIBUTION 1\n#endif\n",
        extra_cpu_preamble="#if 0\n#define OLD_CONTRIBUTION 1\n#endif\n",
    ))
    new = SimpleNamespace(build_options=wp.ModuleBuildOptions())
    configure_query_kernel(caller, old)
    options = wp.get_module_options(caller.module)["extra_build_options"]
    block = "#if 0\n#error caller block was corrupted\n#endif\n"
    options.extra_cuda_preamble = block + options.extra_cuda_preamble
    options.extra_cpu_preamble = block + options.extra_cpu_preamble
    wp.set_module_options({"extra_build_options": options}, module=caller.module)
    device = wp.device_from_jax(jax.devices()[0])
    output, = run_kernel(caller, 1, [], [((1,), wp.int32)], queries=(new,), device=device)
    updated = wp.get_module_options(caller.module)["extra_build_options"]
    assert updated.extra_cpu_preamble == updated.extra_cuda_preamble
    assert updated.extra_cpu_preamble.startswith(block)
    assert "OLD_CONTRIBUTION" not in updated.extra_cpu_preamble
    np.testing.assert_array_equal(output, [7])


@pytest.mark.parametrize("use_cpu", [False, True])
def test_configure_query_kernel_replaces_preamble_in_place(use_cpu):
    @wp.kernel(module="unique", enable_backward=False)
    def caller(output: wp.array[wp.int32]):
        output[0] = 7

    def provider(preamble):
        return SimpleNamespace(build_options=wp.ModuleBuildOptions(
            extra_cpu_preamble=preamble, extra_cuda_preamble=preamble))

    first = provider("#if 0\n#error first provider guard lost\n#endif\n"
                     "#if CALLER_BEFORE != 2\n#error caller prefix moved\n#endif\n")
    second = provider("#if 0\n#error second provider guard lost\n#endif\n"
                      "#define SENGI_TEST_MACRO 7\n")
    before = "#define CALLER_BEFORE 2\n#if CALLER_BEFORE == 2\n"
    after = ("#if defined(SENGI_TEST_MACRO) && SENGI_TEST_MACRO != 7\n"
             "#error caller suffix moved\n#endif\n#endif\n#undef CALLER_BEFORE\n")
    own = provider(before).build_options
    wp.set_module_options({"extra_build_options": own}, module=caller.module)
    configure_query_kernel(caller, first, second)
    options = wp.get_module_options(caller.module)["extra_build_options"]
    options.extra_cpu_preamble += after
    options.extra_cuda_preamble += after
    wp.set_module_options({"extra_build_options": options}, module=caller.module)

    device = "cpu" if use_cpu else wp.device_from_jax(jax.devices()[0])
    cleared, = run_kernel(caller, 1, [], [((1,), wp.int32)], queries=(provider(""),), device=device)
    empty = wp.get_module_options(caller.module)["extra_build_options"]
    for preamble in (empty.extra_cpu_preamble, empty.extra_cuda_preamble):
        assert preamble.startswith(before)
        assert preamble.endswith(after)
        assert "first provider guard lost" not in preamble
        assert "#define SENGI_TEST_MACRO" not in preamble
    np.testing.assert_array_equal(cleared, [7])
    output, = run_kernel(caller, 1, [], [((1,), wp.int32)], queries=(first, second, first), device=device)
    updated = wp.get_module_options(caller.module)["extra_build_options"]
    for preamble in (updated.extra_cpu_preamble, updated.extra_cuda_preamble):
        assert preamble.startswith(before)
        assert preamble.endswith(after)
        assert preamble.count(first.build_options.extra_cpu_preamble) == 1
        assert preamble.count(second.build_options.extra_cpu_preamble) == 1
    np.testing.assert_array_equal(output, [7])


def test_warp_struct_resolves_deferred_annotation_once():
    annotation = wp.array[wp.float32]

    @warp_struct
    class DeferredPayload:
        choices = iter((annotation, wp.array[wp.int32]))
        values: "next(choices)"

    assert struct_fields(DeferredPayload)["values"] is annotation
    payload = DeferredPayload()
    payload.values = wp.empty(1, dtype=wp.float32, device="cpu")
    assert payload.values.dtype is wp.float32


def _open_boundary(dimension, primitive=None):
    if dimension == 2:
        primitive = Segments2() if primitive is None else primitive
        source = primitive.indexed([[0., 0.], [2., 0.]], [[0, 1]])
    else:
        primitive = Triangles3() if primitive is None else primitive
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

        def bind(self, primitive, arithmetic: Arithmetic):
            ops = Euclidean().bind(primitive, arithmetic)
            return replace(ops, native=merge_native_headers(ops.native, ops_headers),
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


@pytest.mark.parametrize("dimension", [2, 3])
def test_robin_strategies_compile_without_geometry_headers(dimension):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    with jax.default_device(jax.devices("cuda")[0]):
        index, boundary = _open_boundary(dimension)

        class HeaderlessPrimitive(type(index.spec.primitive)):
            native = None

        point = jnp.array([1., 1.] if dimension == 2 else [0.5, 0.5, 1.])
        expected = bind_robin_radius(index.spec)(prepare_robin(boundary, 1.), point, 10.)
        primitive = HeaderlessPrimitive()
        index, boundary = _open_boundary(dimension, primitive)
        geometry = replace(primitive.robin_geometry, native=None)
        metric = Euclidean.with_robin_geometry(geometry)
        ops = metric.bind_robin(primitive, FP32)
        assert ops.native is None
        fresh = bind_robin_radius(index.spec, policy=ops)
        assert bind_robin_radius(index.spec, metric=metric) is fresh
        metadata = prepare_robin(boundary, 1.)
        np.testing.assert_array_equal(fresh(metadata, point, 10.), expected)

    closest = fresh.device
    Geometry, Query = primitive.data_type, primitive.space.point_type

    @wp.kernel(module="unique", enable_backward=False)
    def caller(tree: DeviceTree, geometry: Geometry, core: BoundaryCore, features: SilhouetteMeta,
               coefficients: CoefficientMeta, query: Query, values: wp.array(dtype=float)):
        value, status = wp.static(closest)(query, 10., tree, geometry, core, features, coefficients)
        values[0] = value
        values[1] = float(status)

    device = wp.get_device("cuda:0")
    tree, geometry = metadata.data
    args = (device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device),
            device_payload(BoundaryCore, metadata.core, device),
            device_payload(SilhouetteMeta, metadata.silhouette, device),
            device_payload(CoefficientMeta, metadata.coefficients, device), Query(*map(float, point)))
    values, = run_kernel(caller, 1, args, [(2, float)], queries=(fresh,), device=device)
    np.testing.assert_array_equal(values, expected)


def test_silhouette_feature_record_headers_reach_array_and_device(tmp_path):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    device = wp.get_device("cuda:0")
    headers, _ = _native_provider(tmp_path, "unfiltered_feature", "bool accept() { return true; }")

    @wp.func_native("return unfiltered_feature::accept();")
    def accept() -> bool: ...

    with jax.default_device(jax.devices("cuda")[0]):
        index, boundary = _open_boundary(2)
        original = index.spec.primitive.silhouette_features
        feature_primitive = original.feature_spec.primitive
        Item = feature_primitive.item_type

        @wp.func
        def predicate(query: wp.vec2, item: Item):
            return accept()

        @dataclass(frozen=True)
        class Predicate:
            native = None

            def bind(self, primitive, context, arithmetic: Arithmetic):
                return predicate

        features = PredicateFeatures(original.build, original.feature_spec, original.schema,
                                     native=headers, predicate=Predicate())
        bound = bind_silhouette(index.spec, features=features)
        expected = bind_silhouette(index.spec)(boundary, jnp.array([0., 1.]), 8.)
        result = jax.jit(bound)(boundary, jnp.array([0., 1.]), 8.)
        for actual, want in zip(result, expected, strict=True):
            np.testing.assert_array_equal(actual, want)

    closest = bound.device

    @wp.kernel(module="unique", enable_backward=False)
    def caller(tree: DeviceTree, meta: SilhouetteMeta, values: wp.array(dtype=float)):
        point, distance, index, status = wp.static(closest)(wp.vec2(0., 1.), 8., tree, meta)
        values[0] = distance
        values[1] = float(status)

    args = (device_payload(DeviceTree, index.data.tree, device),
            device_payload(SilhouetteMeta, boundary.silhouette, device))
    values, = run_kernel(caller, 1, args, [(2, float)], queries=(bound,), device=device)
    np.testing.assert_array_equal(values, [1., 1.])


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

        def bind_robin(self, primitive, arithmetic: Arithmetic):
            return RobinOps(wp.vec2, (2,), BoundaryCore, SilhouetteMeta, INDEXED_FEATURE_SCHEMA,
                            Euclidean().bind(primitive, arithmetic).valid, CoarseNode(node), ItemLeaf(leaf),
                            GeometryFeature(feature, feature_points), native=policy_headers)

    metric = Metric(metric_headers)
    metadata = prepare_robin(boundary, 1.)

    def bind():
        return bind_robin_radius(index.spec, metric=metric)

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


def test_star_radius_replaces_cached_query_after_header_edit(tmp_path):
    spec = bvh.IndexSpec(Segments2())
    features = spec.primitive.silhouette_features
    builtin_predicate = features.predicate
    headers, helper = _native_provider(tmp_path, "star_predicate", "bool enabled() { return true; }")

    @dataclass(frozen=True)
    class Predicate:
        native: NativeHeaders

        def bind(self, primitive, ops, arithmetic: Arithmetic):
            return builtin_predicate.bind(primitive, ops, arithmetic)

    features = replace(features, predicate=Predicate(headers))
    bound = star_radius.bind(spec, features=features)
    assert star_radius.bind(spec, features=features) is bound
    assert helper in bound.build_options.extra_build_dependencies
    previous = ref(bound)
    helper.write_text(helper.read_text().replace("true", "false"))
    updated = star_radius.bind(spec, features=features)
    assert updated is not bound
    assert updated.silhouette is not bound.silhouette
    assert star_radius.bind(spec, features=features) is updated
    del bound
    gc.collect()
    assert previous() is None


def test_native_result_and_boundary_policies_compose(tmp_path):
    declaration = "int value() { return 1; }"
    result_headers, result_helper = _native_provider(tmp_path, "result_provider", declaration)
    boundary_headers, boundary_helper = _native_provider(tmp_path, "boundary_provider", declaration)

    @wp.struct
    class Result:
        mark: int

    @warp_struct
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
    primitive = Points3()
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
        primitive = Triangles3()
        face = np.array([[1., 0., 0.], [1., 1., 0.], [1., 0., 1.]], dtype=np.float32)
        raw = primitive.indexed(np.vstack((face, -face)), np.arange(6).reshape(2, 3))
    elif primitive_name == "quads":
        primitive = PlanarQuads()
        face = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., 1.], [1., 0., 1.]], dtype=np.float32)
        raw = QuadArrays(np.vstack((face, -face)), np.arange(8, dtype=np.int32).reshape(2, 4))
    elif primitive_name == "points2":
        primitive = Points2()
        raw = primitive.data([[1., 0.], [-1., 0.]])
    else:
        primitive = Segments2()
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

        def bind(self, primitive, arithmetic: Arithmetic):
            ops = Euclidean().bind(primitive, arithmetic)
            return replace(ops, to_score=to_score, native=ops_headers.merged(ops.native))

    @dataclass(frozen=True)
    class Predicate:
        native: NativeHeaders

        def bind(self, primitive, ops, arithmetic: Arithmetic):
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


def test_robin_tuple_references_contribute_native_headers_and_cache_fingerprint(tmp_path):
    headers, dependency = _native_provider(tmp_path, "tuple_refs", "int offset(int value) { return value; }")

    @wp.func_native("return tuple_refs::offset(value);")
    def offset(value: int) -> int: ...

    @wp.func
    def offset_at(features: SilhouetteMeta, node: int):
        return offset(INDEXED_FEATURE_SCHEMA.offset_at(features, node))

    class References(NamedTuple):
        offset_at: wp.Function
        count_at: wp.Function
        reference_at: wp.Function
        native: NativeHeaders

    index, boundary = _open_boundary(2)
    ops = Euclidean().bind_robin(index.spec.primitive, FP32)
    schema = ops.references
    references = References(offset_at, schema.count_at, schema.reference_at, headers)
    policy = replace(ops, references=references)
    first = bind_robin_radius(index.spec, policy)
    assert bind_robin_radius(index.spec, policy) is first
    assert dependency in first.build_options.extra_build_dependencies
    metadata = prepare_robin(boundary, 0.)
    point = jnp.array([0., 1.])
    np.testing.assert_array_equal(first(metadata, point, 10.), [1., 1.])
    dependency.write_text(dependency.read_text() + "\n")
    second = bind_robin_radius(index.spec, policy)
    assert second is not first
    np.testing.assert_array_equal(second(metadata, point, 10.), [1., 1.])


def test_native_record_providers_skip_classes():
    @dataclass(frozen=True)
    class Provider:
        direct: object
        sequence: tuple
        native = None

    instance = CoarseNode(Euclidean().bind_robin(Segments2(), FP32).node.coarse.bound)
    root = Provider(CoarseNode, (CoarseNode, instance))
    assert isinstance(CoarseNode, NativeHeaderProvider)
    assert tuple(native_record_providers(CoarseNode)) == ()
    assert tuple(native_record_providers(root)) == (root, instance)


def test_native_record_providers_traverse_tuple_providers():
    class Provider(NamedTuple):
        nested: tuple
        native: NativeHeaders | None

    child = Provider((), Space2().native)
    root = Provider(((child,), child), None)
    assert tuple(native_record_providers(root)) == (root, child)


def test_native_record_providers_traverse_dataclasses_without_native():
    geometry = Segments2().robin_geometry
    assert geometry.model.cone is INDEXED_CONE
    assert tuple(native_record_providers(geometry)) == (geometry, INDEXED_CONE, INDEXED_FEATURE_SCHEMA)


def test_native_record_providers_visit_back_references_once():
    @dataclass(frozen=True)
    class Provider:
        native: NativeHeaders | None
        parent: object = field(default=None, compare=False)

    root = Provider(None)
    child = Provider(Space2().native, root)
    object.__setattr__(root, "parent", child)
    assert tuple(native_record_providers(root)) == (root, child)


def test_native_record_providers_keep_transient_fields_alive_during_walk():
    @dataclass(frozen=True)
    class Provider:
        native = None

    @dataclass
    class Root:
        first: object = None
        second: object = None

        def __getattribute__(self, name):
            if name in ("first", "second"):
                return Provider()
            return super().__getattribute__(name)

    walk = native_record_providers(Root())
    first = ref(next(walk))
    second = next(walk)
    assert first() is not None
    assert first() is not second
    assert tuple(walk) == ()
    assert first() is None


def test_reused_robin_feature_carries_native_embedding_on_cuda(tmp_path):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    headers, dependency = _native_provider(tmp_path, "robin_embed", "float z() { return 0.0f; }")

    @wp.func_native("return robin_embed::z();")
    def z() -> float: ...

    @wp.func
    def embed(point: wp.vec2):
        return wp.vec3(point[0], point[1], z())

    class NativeSpace(Space2):
        embed_point = embed
        native = headers

    class Source(Segments2):
        space = NativeSpace()

    class Target(Segments2):
        native = None

    with jax.default_device(jax.devices("cuda")[0]):
        index, boundary = _open_boundary(2, Target())
        policy = Euclidean().bind_robin(index.spec.primitive, FP32)
        feature = Euclidean().bind_robin(Source(), FP32).feature
        query = bind_robin_radius(index.spec, replace(policy, feature=feature))
        assert dependency in query.build_options.extra_build_dependencies
        np.testing.assert_array_equal(query(prepare_robin(boundary, 0.), jnp.array([0., 1.]), 10.), [1., 1.])


def test_reused_angular_endpoints_carry_native_projection_on_cuda(tmp_path):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    headers, dependency = _native_provider(tmp_path, "endpoint_project", "float x(float value) { return value; }")

    @wp.func_native("return endpoint_project::x(value);")
    def x(value: float) -> float: ...

    @wp.func
    def project(point: wp.vec3):
        return wp.vec2(x(point[0]), point[1])

    class NativeSpace(Space2):
        project_point = project
        native = headers

    with jax.default_device(jax.devices("cuda")[0]):
        index, boundary = _open_boundary(2)
        features = index.spec.primitive.silhouette_features
        target = VertexFeatures(Space2())
        features = replace(features, feature_spec=bvh.IndexSpec(target))
        metric = Angular.with_endpoints(VertexFeatures(NativeSpace()).endpoints)
        query = bind_silhouette(index.spec, metric, features=features)
        assert target.native is None
        assert dependency in query.build_options.extra_build_dependencies
        point = jnp.array([[0., 1.], [0., -1.]])
        expected = bind_silhouette(index.spec, Angular())(boundary, point, 10.)
        result = query(boundary, point, 10.)
        for actual, want in zip(result, expected, strict=True):
            np.testing.assert_array_equal(actual, want)
        assert int(result[-1]) == 1


def test_composed_binders_validate_native_declarations_before_merging(tmp_path):
    headers, _ = _native_provider(tmp_path, "validated", "int value() { return 1; }")
    primitive = Segments2()
    spec = bvh.IndexSpec(primitive)
    metric_ops = Euclidean().bind(primitive, FP32)
    robin_ops = Euclidean().bind_robin(primitive, FP32)

    class InvalidMetric:
        native = headers

        def bind(self, primitive, arithmetic: Arithmetic):
            return replace(metric_ops, native=False)

        def bind_robin(self, primitive, arithmetic: Arithmetic):
            return replace(robin_ops, native=False)

    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        bind_nearest(spec, InvalidMetric())
    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        bind_robin_radius(spec, metric=InvalidMetric())
    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        bind_euclidean_robin(primitive, metric_ops, replace(primitive.robin_geometry, native=False), FP32)
    with pytest.raises(TypeError, match="require MetricOps"):
        bind_euclidean_robin(primitive, object(), primitive.robin_geometry, FP32)


def test_robin_records_validate_native_declarations_at_construction():
    primitive = Segments2()
    ops = Euclidean().bind_robin(primitive, FP32)
    surface = Euclidean().bind_robin(Triangles3(), FP32)
    Geometry = primitive.data_type

    @wp.func
    def convert(value: float):
        return value

    @wp.func
    def data_bound(query: wp.vec2, tree: DeviceTree, geometry: Geometry, core: BoundaryCore,
                   feature: SilhouetteMeta, meta: CoefficientMeta, node: int):
        return 0.0

    for record in (ops, ops.node, ops.node.coarse, ops.leaf, ops.feature, INDEXED_CONE,
                   surface.node, surface.leaf, surface.feature, ConvertedScores(convert, convert)):
        with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
            replace(record, native=False)
    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        DataNode(data_bound, native=False)
    with pytest.raises(TypeError, match="native must be a NativeHeaders declaration"):
        FusedNode(surface.node.visit, native=False)
