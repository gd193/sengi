"""Boundary measure/PDF contracts and dimension-specific Robin bounds."""
from sengi.warp.contracts import CapabilityFamily
from sengi.util.precision import Arithmetic, CFP32, FP32
from pathlib import Path
from dataclasses import dataclass, replace
from collections import namedtuple
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi import bvh
from sengi.boundary.prepare import prepare_boundary
from sengi.bvh.device_tree import DeviceTree
from sengi.bvh import Config  # noqa: E402

from sengi.primitives.points import Points3
from sengi.primitives.planar_quads import PlanarQuads3
from sengi.primitives.segments import Segments2
from sengi.primitives.triangles import Triangles3
from sengi.metrics.nearest import Angular, Euclidean, projected_euclidean
from sengi.boundary.robin import prepare_robin, prepare_robin_coefficients
from sengi.metrics.robin import (
    CoarseNode, CoefficientMeta, DataFeature, FlatSurface, GeometryFeature, ItemLeaf, PlanarCurve,
    ResumableFusedNode, RobinOps,
)
from sengi.boundary.indexed import INDEXED_CONE, INDEXED_FEATURE_SCHEMA, feature_points
from sengi.geometry.space import Space2, Space3
from sengi.boundary.data import BoundaryCore, ConePredicateFeatures, FeatureSchema, PredicateFeatures, SilhouetteMeta
from sengi.boundary.sampling import MeasureOps, prepare_boundary_sample
from sengi.queries.boundary_sample import RegionOps, bind as bind_boundary_sample
from sengi.queries.robin_radius import bind as bind_robin_radius
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.queries.star_radius import bind as bind_star_radius
from sengi.primitives.triangles.types import TrianglesData3
from sengi.warp.contracts import warp_struct
from sengi.util.headers import NativeHeaders
from tests.support._warp_device import device_payload, run_kernel


@pytest.mark.parametrize("cone", [False, True])
def test_predicate_feature_records_require_a_valid_predicate(cone):
    features = Segments2().silhouette_features
    record_type = ConePredicateFeatures if cone else PredicateFeatures
    visibility = {"visibility": features.visibility} if cone else {}

    class NoncallableBind:
        native = None
        bind = False

    class MissingNative:
        def bind(self, primitive, context, arithmetic: Arithmetic):
            return features.predicate.bind(primitive, context)

    class InvalidNative(MissingNative):
        native = False

    for invalid in (None, NoncallableBind(), MissingNative(), InvalidNative()):
        with pytest.raises(TypeError, match="callable bind|NativeHeaders"):
            record_type(features.build, features.feature_spec, features.schema,
                        predicate=invalid, **visibility)


def _boundary(dimension, large=False, primitive=None):
    if dimension == 2:
        primitive = Segments2() if primitive is None else primitive
        vertices = [[-10, 0], [10, 0]] if large else [[0, 0], [2, 0], [2, 1], [0, 1]]
        indices = [[0, 1]] if large else [[0, 1], [1, 2], [2, 3], [3, 0]]
    else:
        primitive = Triangles3() if primitive is None else primitive
        vertices = [[-10, -10, 0], [10, -10, 0], [0, 10, 0]] if large else [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
        indices = [[0, 1, 2]]
    source = primitive.indexed(vertices, indices)
    index = bvh.build(primitive, source, config=Config(leaf_size_threshold=1))
    return index, prepare_boundary(index, source)


@wp.func
def _ignore_robin_range(query: wp.vec3, geometry: TrianglesData3, core: BoundaryCore,
                        meta: CoefficientMeta, offset: int, count: int, limit: float):
    return limit


@wp.func
def _visit_without_refinement(query: wp.vec3, tree: DeviceTree, geometry: TrianglesData3, core: BoundaryCore,
                              feature: SilhouetteMeta, meta: CoefficientMeta, node: int,
                              lower: wp.vec3, upper: wp.vec3, limit: float):
    return float(0.0), limit, False, True


def _pure_warp_robin_geometry(primitive):
    model = FlatSurface(lambda assembly: (_visit_without_refinement, _ignore_robin_range))
    return replace(primitive.robin_geometry, model=model, native=None)


def test_robin_explicit_geometry_without_native_headers_projects_features():
    index, boundary = _boundary(3)
    metric = Euclidean.with_robin_geometry(_pure_warp_robin_geometry(index.spec.primitive))
    query = bind_robin_radius(index.spec, None, metric)
    dependencies = {Path(path).name for path in query.build_options.extra_build_dependencies}
    assert {"feature.h", "segment_distance.h"} <= dependencies
    point = jnp.array([1., -1., 0.])
    np.testing.assert_array_equal(query(prepare_robin(boundary, 0.), point, 3.), [1., 1.])


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_planar_robin_uses_translated_embedding_on_cuda(tmp_path, arithmetic):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    header = tmp_path / "embed.h"
    header.write_text("CUDA_CALLABLE inline float translated_x(float x) { return x + 128.0f; }\n")
    headers = NativeHeaders((tmp_path,), (header.name,)).merged(Space2().native)

    @wp.func_native("return translated_x(x);")
    def translated_x(x: float) -> float: ...

    @wp.func
    def embed(point: wp.vec2):
        return wp.vec3(translated_x(point[0]), point[1], 0.0)

    @wp.func
    def box_score(point: wp.vec2, lower: wp.vec3, upper: wp.vec3):
        embedded = embed(point)
        delta = wp.max(wp.max(lower - embedded, embedded - upper), wp.vec3(0.0))
        return wp.dot(delta, delta)

    class TranslatedSpace(Space2):
        embed_point = embed
        native = headers

        def embed_points_np(self, points):
            return super().embed_points_np(points) + np.array([128., 0., 0.], points.dtype)

    ordinary = Segments2()
    prepare = ordinary.boundary_preparation.prepare

    def prepare_translated(data):
        core = prepare(data)
        vertices = np.asarray(core.vertices) + np.array([128., 0., 0.], np.float32)
        return core._replace(vertices=vertices)

    class TranslatedSegments(Segments2):
        space = TranslatedSpace()
        euclidean = CapabilityFamily(lambda arithmetic: replace(ordinary.euclidean.specialize(arithmetic), node_bound=box_score, native=headers))
        boundary_preparation = replace(ordinary.boundary_preparation, prepare=prepare_translated)

    with jax.default_device(jax.devices("cuda")[0]):
        vertices = [[-2., -8.], [2., -8.], [2., 8.], [-2., 8.], [-2., 5.5], [-2., 2.5]]
        edges = [[corner, (corner + 1) % len(vertices)] for corner in range(len(vertices))]
        primitive = TranslatedSegments()
        geometry = primitive.indexed(vertices, edges)
        index = bvh.build(primitive, geometry, config=Config(leaf_size_threshold=1))
        boundary = prepare_boundary(index, geometry)
        query = bind_robin_radius(index.spec, arithmetic=arithmetic)
        assert header in query.ops.node.native.to_build_options().extra_build_dependencies
        point = jnp.array([-2., 4.])
        for coefficient, expected in ((1., 0.), (0., 1.5)):
            radius, status = query(prepare_robin(boundary, coefficient), point, 20.)
            np.testing.assert_array_equal(radius, expected)
            np.testing.assert_array_equal(status, 1)


@pytest.mark.parametrize("translated", [False, True])
def test_robin_foreign_flat_surface_uses_metric_templates_on_cuda(tmp_path, translated):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    header = tmp_path / "foreign_face.h"
    header.write_text("""
#pragma once
struct ForeignFace {
    struct Face {
        wp::vec3 a, b, c;
    };
    template <class Geometry>
    CUDA_CALLABLE static Face load(const Geometry &geometry, int slot) {
        const auto ids = geometry.indices.data[slot];
        return {geometry.a.data[slot], geometry.vertices.data[ids[1]], geometry.vertices.data[ids[2]]};
    }
    template <typename A, class Core>
    CUDA_CALLABLE static auto height(const wp::vec3 &p, const Face &face, const Core &, int) {
        // The fixture uses horizontal faces.
        return bvh::abs_value<A>(A::sub(A::from_float(p[2]), A::from_float(face.a[2])));
    }
    template <typename A>
    CUDA_CALLABLE static auto closest_score(A, const wp::vec3 &p, const Face &face) {
        // The test point projects inside the face.
        const auto dz = A::sub(A::from_float(p[2]), A::from_float(face.a[2]));
        return A::mul(dz, dz);
    }
    template <typename A>
    CUDA_CALLABLE static auto farthest_score(const wp::vec3 &p, const Face &face) {
        const auto q = bvh::lift3<bvh::Fp32>(p);
        const auto a = A::squared_distance(q, bvh::lift3<bvh::Fp32>(face.a));
        const auto b = A::squared_distance(q, bvh::lift3<bvh::Fp32>(face.b));
        const auto c = A::squared_distance(q, bvh::lift3<bvh::Fp32>(face.c));
        return A::max(a, A::max(b, c));
    }
};
struct ForeignCone {
    template <class Feature>
    CUDA_CALLABLE static wp::vec2 angles(const Feature &, int) { return wp::vec2(0.0f); }
    template <class Feature>
    CUDA_CALLABLE static wp::vec3 axis(const Feature &, int) { return wp::vec3(0.0f); }
    template <class Feature>
    CUDA_CALLABLE static float radius(const Feature &, int) { return 0.0f; }
};
""")

    def specialize(assembly):
        @wp.func_native(f"return {assembly.range_leaf}<{assembly.arithmetic.native_type}, ForeignFace>(query, geometry, core, meta, offset, count, limit);")
        def leaf(query: wp.vec3, geometry: TrianglesData3, core: BoundaryCore,
                 meta: CoefficientMeta, offset: int, count: int, limit: float) -> float: ...

        @wp.func_native(f"{assembly.node_visit}<ForeignCone>(query, feature, meta, node, lower, upper, limit, score, bound, skip, accepted);")
        def refine(query: wp.vec3, feature: SilhouetteMeta, meta: CoefficientMeta, node: int,
                   lower: wp.vec3, upper: wp.vec3, limit: float, score: wp.ref[float], bound: wp.ref[float],
                   skip: wp.ref[bool], accepted: wp.ref[bool]): ...

        @wp.func
        def visit(query: wp.vec3, tree: DeviceTree, geometry: TrianglesData3, core: BoundaryCore,
                  feature: SilhouetteMeta, meta: CoefficientMeta, node: int,
                  lower: wp.vec3, upper: wp.vec3, limit: float):
            score, bound, skip, accepted = float(0.), float(limit), bool(False), bool(False)
            refine(query, feature, meta, node, lower, upper, limit, score, bound, skip, accepted)
            return score, bound, skip, accepted

        return visit, leaf

    with jax.default_device(jax.devices("cuda")[0]):
        primitive = Triangles3()
        if translated:
            @wp.func
            def embed(point: wp.vec3):
                return point + wp.vec3(128., 0., 0.)

            @wp.func
            def box_score(point: wp.vec3, lower: wp.vec3, upper: wp.vec3):
                embedded = embed(point)
                delta = wp.max(wp.max(lower - embedded, embedded - upper), wp.vec3(0.0))
                return wp.dot(delta, delta)

            class TranslatedSpace(Space3):
                embed_point = embed

                def embed_points_np(self, points):
                    return points + np.array([128., 0., 0.], points.dtype)

            prepare = primitive.boundary_preparation.prepare

            def prepare_translated(data):
                core = prepare(data)
                vertices = np.asarray(core.vertices) + np.array([128., 0., 0.], np.float32)
                return core._replace(vertices=vertices)

            class TranslatedTriangles(Triangles3):
                space = TranslatedSpace()
                euclidean = CapabilityFamily(lambda arithmetic, original=primitive.euclidean:
                    replace(original.specialize(arithmetic), node_bound=box_score))
                boundary_preparation = replace(primitive.boundary_preparation, prepare=prepare_translated)

            primitive = TranslatedTriangles()

        index, boundary = _boundary(3, large=True, primitive=primitive)
        model = FlatSurface(specialize, FP32.native.merged(NativeHeaders((tmp_path,), (header.name,))))
        geometry = replace(index.spec.primitive.robin_geometry, model=model)
        query = bind_robin_radius(index.spec, metric=Euclidean.with_robin_geometry(geometry))
        radius, status = query(prepare_robin(boundary, 4.), jnp.array([0., 0., 1.]), 3.)
        np.testing.assert_allclose(radius, 4. / 3., rtol=8e-6)
        assert int(status) == 1


def test_robin_geometry_validates_model_and_callbacks():
    geometry = Segments2().robin_geometry
    with pytest.raises(TypeError, match="requires a ConeGeometry"):
        PlanarCurve(object())
    with pytest.raises(TypeError, match="specialize must be callable"):
        FlatSurface(object())
    with pytest.raises(TypeError, match="model must be PlanarCurve or FlatSurface"):
        replace(geometry, model=object())
    with pytest.raises(TypeError, match="Robin references must declare"):
        replace(geometry, references=object())
    with pytest.raises(TypeError, match="expected a decorated Warp Function"):
        replace(geometry, references=replace(geometry.references, offset_at=lambda *_: 0))


@pytest.mark.parametrize(("primitive", "changes", "message"), [
    (Triangles3(), {"model": PlanarCurve(INDEXED_CONE)}, "PlanarCurve requires 2D"),
    (Segments2(), {"vertex_count": 3}, "PlanarCurve requires 2D"),
    (Segments2(), {"model": Triangles3().robin_geometry.model}, "FlatSurface requires 3D"),
    (Triangles3(), {"vertex_count": 2}, "FlatSurface requires 3D"),
])
def test_robin_bind_rejects_incompatible_model(primitive, changes, message):
    geometry = replace(primitive.robin_geometry, **changes)
    with pytest.raises(TypeError, match=message):
        bind_robin_radius(bvh.IndexSpec(primitive), metric=Euclidean.with_robin_geometry(geometry))


def test_robin_range_leaf_carries_foreign_node_headers_and_invalidates_after_edit(tmp_path):
    path = tmp_path / "robin_node.h"
    path.write_text("#pragma once\nCUDA_CALLABLE inline float foreign_robin_scale(float bound) { return bound * 0.0f; }\n")

    @wp.func_native("return foreign_robin_scale(bound);")
    def scale(bound: float) -> float: ...

    box_score = Triangles3().euclidean.specialize(FP32).node_bound

    @wp.func
    def foreign_bound(query: wp.vec3, lower: wp.vec3, upper: wp.vec3):
        return scale(wp.static(box_score)(query, lower, upper))

    class ForeignBound(Triangles3):
        euclidean = CapabilityFamily(lambda arithmetic: replace(Triangles3().euclidean.specialize(arithmetic), node_bound=foreign_bound,
                            native=Triangles3().euclidean.specialize(FP32).native.merged(NativeHeaders((tmp_path,), (path.name,)))))

    primitive = ForeignBound()
    index, boundary = _boundary(3, primitive=primitive)
    metadata = prepare_robin(boundary, 0.)
    point = jnp.array([1., -1., 0.])
    metric = Euclidean.with_robin_geometry(_pure_warp_robin_geometry(primitive))
    first = bind_robin_radius(index.spec, metric=metric)
    assert str(path) in first.build_options.extra_cuda_preamble
    assert path in first.build_options.extra_build_dependencies
    np.testing.assert_array_equal(first(metadata, point, 3.), [1., 1.])

    path.write_text(path.read_text().replace("0.0f", "1.0f"))
    second = bind_robin_radius(index.spec, metric=metric)
    assert second is not first
    np.testing.assert_array_equal(second(metadata, point, 3.), [1., 1.])


def test_robin_resume_strategy_requires_coarse_node():
    with pytest.raises(TypeError, match="CoarseNode"):
        ResumableFusedNode(_ignore_robin_range, None)


@pytest.mark.parametrize("dimension", [2, 3])
def test_warp_boundary_sample_measure_batching_and_nulls(dimension):
    index, boundary = _boundary(dimension)
    metadata = prepare_boundary_sample(index.spec, boundary)
    sampler = bind_boundary_sample(index.spec)
    randoms = jnp.asarray(np.column_stack(((np.arange(60)+.5)/60, np.full(60, .36), np.full(60, .25))), jnp.float32)
    points = jnp.zeros((60, dimension), jnp.float32)
    outputs = jax.jit(sampler)(metadata, points, jnp.inf, randoms)
    point, normal, pdf, ids, status = map(np.asarray, outputs)
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_allclose(pdf, 1./np.asarray(boundary.core.primitive_measure).sum(), rtol=3e-6)
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1., atol=1e-6)
    if dimension == 2:
        np.testing.assert_array_equal(np.bincount(ids, minlength=4), [20, 10, 20, 10])
    else:
        np.testing.assert_allclose(point, np.tile([.9, .3, 0.], (60, 1)), atol=1e-6)
    nested = jax.jit(jax.vmap(sampler, in_axes=(None, 0, None, 0)))(
        metadata, points.reshape(3, 20, dimension), jnp.inf, randoms.reshape(3, 20, 3))
    np.testing.assert_allclose(nested[0].reshape(60, dimension), outputs[0])
    rejected = sampler(metadata, points, 0., randoms)
    np.testing.assert_array_equal(rejected[2], 0.)
    np.testing.assert_array_equal(rejected[3], -1)
    np.testing.assert_array_equal(rejected[4], 0)


def test_lbvh_boundary_metadata_uses_topology_order():
    primitive = Segments2()
    x = np.array([4, 0, 7, 2, 6, 1, 5, 3], np.float32)
    a = np.column_stack((x, np.zeros_like(x)))
    b = np.column_stack((x, x + 1))
    indices = np.column_stack((np.arange(8), np.arange(8) + 8))
    source = primitive.indexed(np.vstack((a, b)), indices)
    index = bvh.build(primitive, source, config=Config(leaf_size_threshold=1), builder="lbvh")
    tree = index.data.tree
    boundary = prepare_boundary(index, source)
    left = np.asarray(tree.node_left)
    assert np.any((left >= 0) & (left < np.arange(len(left))))
    ids = np.asarray(tree.prim_ids)
    assert not np.array_equal(ids, np.arange(len(x)))
    sampling = prepare_boundary_sample(index.spec, boundary)
    coefficients = prepare_robin_coefficients(tree, x + 1)
    np.testing.assert_array_equal(sampling.primitive_weight, x[ids] + 1)
    np.testing.assert_array_equal(sampling.node_weight[0], (x + 1).sum())
    np.testing.assert_array_equal(coefficients.primitive_bounds[:, 0], x[ids] + 1)
    np.testing.assert_array_equal(coefficients.node_bounds[0], [1., 8.])
    point, _, pdf, face, status = bind_boundary_sample(index.spec)(
        sampling, jnp.zeros(2), jnp.inf, jnp.array([.2, .3, .4]))
    assert status == 1 and point[0] == x[face]
    np.testing.assert_allclose(pdf, 1. / (x + 1).sum())


def test_warp_triangle_boundary_sample_uses_indexed_vertices():
    vertices = np.array([[-2**25, -2**25, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    primitive = Triangles3()
    source = primitive.indexed(vertices, [[0, 1, 2]])
    index = bvh.build(primitive, source)
    boundary = prepare_boundary(index, source)
    metadata = prepare_boundary_sample(index.spec, boundary)
    np.testing.assert_array_equal(boundary.core.primitive_normal, [[0, 0, 1]])
    np.testing.assert_array_equal(boundary.core.primitive_measure, [2**25])
    np.testing.assert_array_equal(np.abs(np.asarray(boundary.silhouette.feature_n0)[:, 2]), 1)

    parameter = np.nextafter(np.float32(1), np.float32(0))
    randoms = jnp.asarray([.5, parameter, .5], jnp.float32)
    root = np.sqrt(np.float64(parameter))
    expected = (1 - root) * vertices[0].astype(np.float64) + root * np.array([.5, .5, 0])
    query = jnp.zeros(3, jnp.float32)
    sample = jax.jit(bind_boundary_sample(index.spec))
    point, normal, pdf, face, status = sample(metadata, query, jnp.inf, randoms)

    np.testing.assert_allclose(point, expected.astype(np.float32), rtol=2.0**-22, atol=0.)
    np.testing.assert_array_equal(normal, [0, 0, 1])
    np.testing.assert_allclose(pdf, 2.**-25, rtol=1e-7)
    assert int(face) == 0 and int(status) == 1


@wp.func
def _nonuniform_sample(item: Any, u: wp.vec2):
    edge = item.b-item.a
    t = wp.sqrt(u[0])
    return item.a+t*edge, wp.vec2(0.0, -1.0), 2.0*t/wp.length(edge)


@wp.func
def _region_valid(query: float, cap: float):
    return wp.isfinite(query) and cap >= 0.0


@wp.func
def _region_overlaps(query: float, cap: float, lower: wp.vec3, upper: wp.vec3):
    return lower[0] <= query


@wp.func
def _region_contains(query: float, cap: float, point: wp.vec2):
    return point[0] <= query


def test_warp_boundary_custom_measure_and_exact_region_membership():
    primitive = Segments2()
    source = primitive.indexed([[0, 0], [1, 0], [2, 0], [4, 0]],
        [[0, 1], [2, 3]])
    index = bvh.build(primitive, source, config=Config(leaf_size_threshold=1))
    boundary = prepare_boundary(index, source, silhouettes=False)
    measure = MeasureOps(_nonuniform_sample, lambda core: np.where(np.asarray(core.primitive_measure) == 1., 9., 1.))
    region = RegionOps(wp.float32, (), _region_valid, _region_overlaps, _region_contains)
    metadata = prepare_boundary_sample(index.spec, boundary, measure)
    sampler = bind_boundary_sample(index.spec, measure, region)
    point, _, pdf, ids, status = jax.jit(sampler)(metadata, jnp.array([.25, .25, 4., 4.]), 0.,
        jnp.array([[.05, .04, .3], [.95, .64, .3], [.95, .64, .3], [.05, 0., .3]]))
    np.testing.assert_allclose(np.asarray(point)[[0, 2]], [[.2, 0], [3.6, 0]], atol=1e-6)
    np.testing.assert_allclose(pdf, [.4, 0, .08, 0], atol=1e-6)
    np.testing.assert_array_equal(ids, [0, -1, 1, -1])
    np.testing.assert_array_equal(status, [1, 0, 1, 0])


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_warp_robin_dimension_correct_bounds_and_dynamic_coefficients(dimension, arithmetic):
    index, boundary = _boundary(dimension, large=True)
    query = jax.jit(bind_robin_radius(index.spec, arithmetic=arithmetic))
    point = jnp.array([0., 1.] if dimension == 2 else [0., 0., 1.])
    expected = [np.sqrt(2.)*np.exp(.5), np.exp(.25)] if dimension == 2 else [1.5*np.sqrt(3.), 4./3.]
    for coefficient, radius in zip([1., 4., np.inf], [*expected, 1.], strict=True):
        metadata = prepare_robin(boundary, coefficient)
        actual, status = query(metadata, point, 10.)
        np.testing.assert_allclose(actual, radius, rtol=8e-6)
        assert int(status) == 1
    metadata = prepare_robin(boundary, 0.)
    actual, status = query(metadata, point, .5)
    np.testing.assert_array_equal([actual, status], [.5, 1.])
    actual, status = query(metadata, jnp.full((2, dimension), jnp.nan), jnp.array([1., -1.]))
    assert np.isnan(actual).all()
    np.testing.assert_array_equal(status, -1)


@pytest.mark.parametrize("coefficient, far_endpoint", [(2., False), (.5, True)])
@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_segment_robin_returns_unscaled_radius_at_closed_cap(coefficient, far_endpoint, arithmetic):
    primitive = Segments2()
    vertices = [[-8, 0], [-1, 0], [1, 0], [8, 0], [8, 10], [-8, 10]]
    edges = [[i, (i + 1) % len(vertices)] for i in range(len(vertices))]
    source = primitive.indexed(vertices, edges)
    index = bvh.build(primitive, source)
    coefficients = np.zeros(len(edges), np.float32)
    coefficients[1] = coefficient
    metadata = prepare_robin(prepare_boundary(index, source), coefficients)

    height = .75
    far2 = 1. + height**2
    stationary2 = 2. * height / coefficient
    assert (stationary2 > far2) == far_endpoint
    assert stationary2 > height**2
    distance2 = min(stationary2, far2)
    expected = np.sqrt(distance2) * np.exp(height / (coefficient * distance2))
    tolerance = 2. * np.finfo(np.float32).eps * expected
    caps = np.array([expected - 3. * tolerance, expected + 3. * tolerance, 6.], np.float32)
    radii, statuses = bind_robin_radius(index.spec, arithmetic=arithmetic)(
        metadata, np.tile([0., height], (len(caps), 1)).astype(np.float32), caps,
    )

    np.testing.assert_array_equal(statuses, 1)
    np.testing.assert_array_equal(radii[0], caps[0])
    np.testing.assert_allclose(radii[1:], expected, atol=tolerance, rtol=0.)


def test_segment_robin_cone_preserves_nearby_stationary_witness():
    primitive = Segments2()
    epsilon = 2.**-23
    vertices = [(1 + i * epsilon, y * .006) for i in (1, 258) for y in range(-4, 5)]
    edges = [(j + i, j + i + 1) for j in (0, 9) for i in range(8)]
    source = primitive.indexed(vertices, edges)
    index = bvh.build(primitive, source, builder="sah", config=Config(leaf_size_threshold=2))
    metadata = prepare_robin(prepare_boundary(index, source), 1.)
    point = np.array([1 - 28 * epsilon, .000125], np.float32)
    height = 29 * epsilon
    expected = np.sqrt(2. * np.e * height)
    cap = np.float32(expected * 1.005)

    radius, status = bind_robin_radius(index.spec)(metadata, point, cap)
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_allclose(radius, expected, rtol=2. * epsilon, atol=0.)


@pytest.mark.parametrize("upper_coefficient", [0., 1.], ids=["zero", "mixed"])
def test_segment_cone_preserves_tangent_features(upper_coefficient):
    primitive = Segments2()
    xs = np.arange(-21, 22, 2) * .001
    vertices = [(x, y) for y in (1., 1. + 19 * 2.**-23) for x in xs]
    edges = [(j + i, j + i + 1) for j in (0, len(xs)) for i in range(len(xs) - 1)]
    source = primitive.indexed(vertices, edges)
    index = bvh.build(primitive, source, config=Config(leaf_size_threshold=2))
    boundary = prepare_boundary(index, source)
    coefficients = np.repeat(np.array([0., upper_coefficient], np.float32), len(xs) - 1)
    metadata = prepare_robin(boundary, coefficients)
    caps = np.array([.0008, .001, .0012, .0014, .002, .003, .004, .01], np.float32)
    points = np.broadcast_to(np.array([0., 1.], np.float32), (len(caps), 2))

    closest, distances, _, statuses = bind_silhouette(index.spec)(boundary, points, caps)
    assert statuses[0] == 0
    np.testing.assert_array_equal(statuses[1:], 1)
    np.testing.assert_allclose(distances[1:], .001, rtol=2. * 2.**-23, atol=0.)
    np.testing.assert_allclose(np.abs(closest[1:, 0]), .001, rtol=2. * 2.**-23, atol=0.)
    np.testing.assert_array_equal(closest[1:, 1], 1.)

    for query, data in ((bind_star_radius(index.spec), boundary),
                        (bind_robin_radius(index.spec), metadata)):
        radii, statuses = query(data, points, caps)
        np.testing.assert_array_equal(statuses, 1)
        np.testing.assert_array_equal(radii[0], caps[0])
        np.testing.assert_allclose(radii[1:], .001, rtol=2. * 2.**-23, atol=0.)


@pytest.mark.parametrize("primitive", [Triangles3(), PlanarQuads3()], ids=["triangles", "quads"])
def test_surface_robin_cone_preserves_nearby_stationary_witness(primitive):
    epsilon = 2.**-23
    size = 9
    coordinates = .006 * np.arange(-4, 5)
    vertices = [(1 + i * epsilon, y, z) for i in (1, 258) for y in coordinates for z in coordinates]
    cells = [(k, k + size, k + size + 1, k + 1)
             for sheet in (0, size**2) for row in range(size - 1) for col in range(size - 1)
             for k in (sheet + row * size + col,)]
    if isinstance(primitive, Triangles3):
        faces = [(a, b, c) for a, b, c, _ in cells] + [(a, c, d) for a, _, c, d in cells]
    else:
        faces = cells
    source = primitive.indexed(vertices, faces)
    index = bvh.build(primitive, source, builder="sah", config=Config(leaf_size_threshold=2))
    metadata = prepare_robin(prepare_boundary(index, source), 1.)
    point = np.array([1 - 28 * epsilon, .000125, .001], np.float32)
    expected = np.sqrt(6.75 * 29 * epsilon)

    radius, status = bind_robin_radius(index.spec)(metadata, point, np.float32(expected * 1.005))
    np.testing.assert_array_equal(status, 1)
    np.testing.assert_allclose(radius, expected, rtol=2. * epsilon, atol=0.)


@warp_struct
class CurveData:
    starts: wp.array(dtype=wp.vec2)
    stops: wp.array(dtype=wp.vec2)


@warp_struct
class CurveItem:
    first: wp.vec2
    last: wp.vec2


class CurveArrays(NamedTuple):
    starts: jax.Array
    stops: jax.Array
    vertices: jax.Array
    indices: jax.Array


@wp.func
def load_curve(data: CurveData, slot: int):
    item = CurveItem()
    item.first = data.starts[slot]
    item.last = data.stops[slot]
    return item


@wp.func
def curve_vertex(item: CurveItem, corner: int):
    return item.first if corner == 0 else item.last


@wp.func
def curve_bounds(item: CurveItem):
    lo, hi = wp.min(item.first, item.last), wp.max(item.first, item.last)
    return wp.vec3(lo[0], lo[1], 0.), wp.vec3(hi[0], hi[1], 0.)


@wp.func
def closest_on_curve(point: wp.vec2, item: CurveItem):
    edge = item.last - item.first
    t = wp.clamp(wp.dot(point - item.first, edge) / wp.dot(edge, edge), 0., 1.)
    return item.first + t * edge


@dataclass(frozen=True)
class AlternateCurve:
    native = None
    space = Space2()
    data_type = CurveData
    item_type = CurveItem
    load = load_curve
    bounds_of_item = curve_bounds
    euclidean = CapabilityFamily(lambda arithmetic, space=space, data_type=data_type, load=load: projected_euclidean(space, data_type, load, closest_on_curve, arithmetic=arithmetic))
    boundary_preparation = Segments2().boundary_preparation
    silhouette_features = Segments2().silhouette_features
    robin_geometry = replace(Segments2().robin_geometry, load_face=load_curve, vertex=curve_vertex)

    indexed = Segments2().indexed
    bounds = Segments2().bounds

    def pack(self, data, ids):
        return CurveArrays(data.a[ids], data.b[ids], data.vertices, data.indices[ids])


@pytest.mark.parametrize("primitive", [Segments2(), AlternateCurve()], ids=["segments", "alternate"])
@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_curve_robin_oblique_far_endpoint_and_contact(primitive, arithmetic):
    # Collinear neighbors keep the active segment's endpoints out of the
    # feature minimum for the separated query.
    vertices = [[-8., -8.], [0., 0.], [1., 1.], [8., 8.], [8., -8.]]
    edges = [(i, (i + 1) % len(vertices)) for i in range(len(vertices))]
    source = primitive.indexed(vertices, edges)
    index = bvh.build(primitive, source, config=Config(leaf_size_threshold=1))
    coefficient = .25
    metadata = prepare_robin(prepare_boundary(index, source), [0., coefficient, 0., 0., 0.])
    query = bind_robin_radius(index.spec, arithmetic=arithmetic)

    height, far2 = .5 / np.sqrt(2.), 1.25
    exponent = 2. * height / (coefficient * far2)
    assert 1.75 < exponent < 3.
    far_radius = np.sqrt(far2) * np.exp(.5 * exponent)
    near_height = 2.**-18 / np.sqrt(2.)
    near_radius = np.sqrt(2. * np.e * near_height / coefficient)
    epsilon = 2.**-23
    caps = np.array([far_radius * (1. - 6. * epsilon), far_radius * (1. + 6. * epsilon),
                     6., 6., 6.], np.float32)
    points = np.array([[1., .5]] * 3 + [[.5, .5], [.5, .5 + 2.**-18]], np.float32)
    radii, statuses = query(metadata, points, caps)
    np.testing.assert_array_equal(statuses, 1)
    np.testing.assert_array_equal(radii[0], caps[0])
    np.testing.assert_allclose(radii[1:], [far_radius, far_radius, 0., near_radius],
                               rtol=2. * epsilon, atol=0.)

    Geometry = primitive.data_type
    Core, Feature, Coefficients = query.group_types
    evaluate = query.device

    @wp.kernel(module="unique", enable_backward=False)
    def caller(tree: DeviceTree, geometry: Geometry, core: Core, feature: Feature,
               coefficients: Coefficients, points: wp.array(dtype=wp.vec2), caps: wp.array(dtype=float),
               radii: wp.array(dtype=float), statuses: wp.array(dtype=int)):
        i = wp.tid()
        radius, status = wp.static(evaluate)(points[i], caps[i], tree, geometry, core, feature, coefficients)
        radii[i] = radius
        statuses[i] = status

    device = "cuda:0" if jax.default_backend() == "gpu" else "cpu"
    inputs = [device_payload(schema, payload, device) for schema, payload in (
        (DeviceTree, index.data.tree), (Geometry, index.data.geometry), (Core, metadata.core),
        (Feature, metadata.silhouette), (Coefficients, metadata.coefficients),
    )]
    inputs.extend([wp.array(points, dtype=wp.vec2, device=device), wp.array(caps, dtype=float, device=device)])
    caller_result = run_kernel(caller, len(caps), inputs, [(len(caps), float), (len(caps), int)],
                               queries=(query,), device=device)
    # Array modules enable fast math. The caller's exponential can round differently.
    np.testing.assert_allclose(caller_result[0], radii, rtol=2. * epsilon, atol=0.)
    np.testing.assert_array_equal(caller_result[1], statuses)


def test_warp_boundary_policy_and_coefficient_validation():
    index, boundary = _boundary(2)
    for bad in (-1., np.nan, 1e40, 1j):
        with pytest.raises((ValueError, TypeError)):
            prepare_robin_coefficients(index.data.tree, bad)
    with pytest.raises(ValueError, match="minimum exceeds"):
        prepare_robin_coefficients(index.data.tree, 1.00000004, 1.00000003)
    values = prepare_robin_coefficients(index.data.tree, .1).primitive_bounds
    assert np.all(np.asarray(values[:, 0], np.float64) <= .1)
    assert np.all(np.asarray(values[:, 1], np.float64) >= .1)
    with pytest.raises(TypeError, match="metric"):
        bind_robin_radius(index.spec, metric=Angular())
    for bind in (bind_robin_radius, bind_boundary_sample):
        with pytest.raises(TypeError, match="capability"):
            bind(bvh.IndexSpec(Points3()))
    with pytest.raises(ValueError, match="silhouette"):
        prepare_robin(replace(boundary, silhouette=None), 1.)


@warp_struct
class _CustomRobinCore:
    limit: wp.array(dtype=wp.float32)


@warp_struct
class _CustomRobinFeatures:
    slots: wp.array(dtype=wp.int32)
    starts: wp.array(dtype=wp.int32)
    lengths: wp.array(dtype=wp.int32)
    limit: wp.array(dtype=wp.float32)


def test_warp_custom_robin_policy_uses_conservative_closest_surface_ball():
    from sengi.metrics.nearest import Euclidean

    index, boundary = _boundary(3, large=True)
    nearest = Euclidean().bind(index.spec.primitive, FP32)

    @wp.func
    def node(query: wp.vec3, lower: wp.vec3, upper: wp.vec3, coefficients: wp.vec2):
        return wp.sqrt(wp.static(nearest.node_bound)(query, lower, upper))

    @wp.func
    def leaf(query: wp.vec3, item: Any, coefficient: float):
        point, score = wp.static(nearest.evaluate_item)(query, item, wp.inf)
        return wp.sqrt(score)

    @wp.func
    def feature(query: wp.vec3, a: wp.vec3, b: wp.vec3, n0: wp.vec3, n1: wp.vec3):
        return wp.inf

    policy = RobinOps(wp.vec3, (3,), BoundaryCore, SilhouetteMeta, INDEXED_FEATURE_SCHEMA, nearest.valid,
                      CoarseNode(node), ItemLeaf(leaf), GeometryFeature(feature, feature_points), native=nearest.native)
    result = jax.jit(bind_robin_radius(index.spec, policy))(
        prepare_robin(boundary, 1.), jnp.array([0., 0., 1.]), 10.)
    np.testing.assert_array_equal(result, [1., 1.])

    @wp.func
    def zero_node(query: wp.vec3, lower: wp.vec3, upper: wp.vec3, coefficients: wp.vec2):
        return 0.0

    @wp.func
    def feature_data(query: wp.vec3, tree: Any, geometry: Any, core: _CustomRobinCore,
                     features: _CustomRobinFeatures, coefficients: Any, node: int, index: int):
        value = features.limit[index]
        return wp.where(wp.isnan(value), value, wp.min(core.limit[0], value))

    @wp.func
    def offset(meta: _CustomRobinFeatures, node: int) -> int:
        return meta.starts[node]

    @wp.func
    def count(meta: _CustomRobinFeatures, node: int) -> int:
        return meta.lengths[node]

    @wp.func
    def reference(meta: _CustomRobinFeatures, slot: int) -> int:
        return meta.slots[slot]

    @wp.func
    def arrays(meta: _CustomRobinFeatures):
        return meta.starts, meta.lengths, meta.slots

    schema = FeatureSchema(lambda meta: meta.starts, lambda meta: meta.lengths,
                           lambda meta: meta.slots, offset, count, reference, arrays)
    policy = RobinOps(wp.vec3, (3,), _CustomRobinCore, _CustomRobinFeatures, schema, nearest.valid,
                      CoarseNode(zero_node), ItemLeaf(leaf), DataFeature(feature_data), native=nearest.native)
    query = jax.jit(bind_robin_radius(index.spec, policy))
    Core = namedtuple("CustomRobinCore", _CustomRobinCore.vars)
    Features = namedtuple("CustomRobinFeatures", _CustomRobinFeatures.vars)
    core = Core(jnp.array([.75]))
    features = Features(jnp.array([0], jnp.int32), jnp.array([0], jnp.int32),
                        jnp.array([1], jnp.int32), jnp.array([.5]))
    metadata = prepare_robin(boundary, 1.)._replace(core=core, silhouette=features)
    for limit in (.5, .25):
        metadata = metadata._replace(silhouette=features._replace(limit=jnp.array([limit])))
        np.testing.assert_array_equal(query(metadata, jnp.array([0., 0., 1.]), 10.), [limit, 1.])
    for bad in (np.nan, -1.):
        for limits in ([bad, .5], [.5, bad]):
            invalid = Features(jnp.array([0, 1], jnp.int32), jnp.array([0], jnp.int32),
                               jnp.array([2], jnp.int32), jnp.array(limits))
            value, status = query(metadata._replace(silhouette=invalid), jnp.array([0., 0., 1.]), 10.)
            assert np.isnan(value) and int(status) == -1


def test_bound_boundary_queries_reject_incompatible_data_during_tracing():
    from sengi.queries import classification, region_classify, silhouette, star_radius

    triangles, _ = _boundary(3)
    segment_index, segments = _boundary(2)
    sample = prepare_boundary_sample(segment_index.spec, segments)
    robin = prepare_robin(segments, 0.)
    point = jnp.zeros(3)
    spec = triangles.spec
    cases = [
        (classification.bind(spec), (segments, point)),
        (region_classify.bind(spec), (segments, point, point)),
        (silhouette.bind(spec), (segments, point)),
        (star_radius.bind(spec), (segments, point, 1.)),
        (bind_boundary_sample(spec), (sample, point, 1., point)),
        (bind_robin_radius(spec), (robin, point)),
    ]
    assert sample.data is robin.data is segments.data
    for query, args in cases:
        with pytest.raises(TypeError, match="bound primitive or geometry schema"):
            jax.jit(query).lower(*args)


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
@pytest.mark.parametrize(("primitive", "vertices", "draws"), [
    (Triangles3(), [[0, 0, 1], [1, 0, 1], [0, 1, 1]],
     [.09417730569839478, .5264789462089539, .975622296333313]),
    (Triangles3(), [[1, 0, 0], [1, 1, 0], [1, 1, 1]],
     [.09417730569839478, .5264789462089539, .975622296333313]),
    (PlanarQuads3(), [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
     [.08925092220306396, .7739560008049011, .6545714735984802]),
], ids=["triangle-z", "triangle-x", "quad-x"])
def test_surface_sample_can_be_repeated_at_zero_cap(arithmetic, primitive, vertices, draws):
    source = primitive.indexed(vertices, [list(range(len(vertices)))])
    index = bvh.build(primitive, source)
    metadata = prepare_boundary_sample(index.spec, prepare_boundary(index, source))
    sample = jax.jit(bind_boundary_sample(index.spec, arithmetic=arithmetic))
    draws = np.float32(draws)
    point, _, _, face, status = sample(metadata, np.zeros(3, np.float32), np.inf, draws)
    assert int(face) == 0 and int(status) == 1
    repeated, _, _, face, status = sample(metadata, point, 0., draws)
    assert int(face) == 0 and int(status) == 1
    np.testing.assert_array_equal(repeated, point)
    assert np.all(np.asarray(point) >= np.min(vertices, axis=0))
    assert np.all(np.asarray(point) <= np.max(vertices, axis=0))


@pytest.mark.parametrize("active", [False, True], ids=["inactive-face", "node-upper-bound"])
def test_cfp32_surface_robin_near_activation(active):
    primitive = Triangles3()
    # The two center triangles have Robin coefficients. The coplanar skirt
    # moves the nearest silhouette to the outer square.
    r, s = 1e10, 1e-6
    vertices = [[0, 0, 0], [s, 0, 0], [s, s, 0], [0, s, 0],
                [-r, -r, 0], [r, -r, 0], [r, r, 0], [-r, r, 0]]
    faces = [[0, 1, 2], [0, 2, 3]]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(([i, i + 4, j + 4], [i, j + 4, j]))
    source = primitive.indexed(vertices, faces)
    index = bvh.build(primitive, source, config=Config(leaf_size_threshold=1))
    mu = np.float32(1 / 3)
    metadata = prepare_robin(prepare_boundary(index, source), [mu, mu] + [0.] * 8)
    z = np.nextafter(np.float32(3), np.float32(np.inf if active else 0))
    if active:
        z = np.nextafter(z, np.float32(np.inf))
    query = bind_robin_radius(index.spec, arithmetic=CFP32)
    radius, status = query(metadata, np.float32([0, 0, z]), np.inf)
    assert int(status) == 1
    if active:
        far2 = float(z)**2 + 2 * float(np.float32(s))**2
        scale = float(mu) * far2
        expected = np.sqrt(far2) * scale / (scale - float(z))
    else:
        expected = r
    np.testing.assert_allclose(radius, expected, rtol=2e-6)


def test_morton_order_preserves_boundary_metadata_and_draws():
    from sengi.queries import classification, region_classify
    from sengi.warp.sort import morton_order

    index, boundary = _boundary(2)
    spec = index.spec
    points = jnp.array([[3., .25], [-.5, .25], [.5, .25]])
    caps = jnp.array([2., .1, 1.])
    draws = jnp.array([[.15, .2, .4], [.25, .6, .9], [.85, .75, .25]])
    order = morton_order(spec.primitive.space, points)
    for query, args in [
        (classification.bind(spec), (boundary, points)),
        (region_classify.bind(spec), (boundary, points - .1, points + .1)),
        (bind_silhouette(spec), (boundary, points, caps)),
        (bind_star_radius(spec), (boundary, points, caps)),
        (bind_boundary_sample(spec), (prepare_boundary_sample(spec, boundary), points, caps, draws)),
        (bind_robin_radius(spec), (prepare_robin(boundary, 1.), points, caps)),
    ]:
        run = jax.jit(query)
        expected = run(*args)
        actual = run(*args, order=order)
        for out, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(out, reference)
