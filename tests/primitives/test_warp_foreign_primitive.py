"""An indexed convex quad supplies its own primitive and boundary operations."""
from pathlib import Path
import shutil
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi import bvh
from sengi.boundary.prepare import prepare_boundary
from sengi.queries import boundary_sample, classification, region
from sengi.boundary.data import BoundaryPreparationOps
from sengi.boundary.sampling import MeasureOps, prepare_boundary_sample
from sengi.bvh.device_tree import DeviceTree
from sengi.metrics.nearest import Euclidean
from sengi.queries.knn import bind as bind_knn
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.radius import bind as bind_radius
from sengi.queries.rays import bind as bind_rays
from sengi.bvh import Config  # noqa: E402
from tests.support._warp_device import device_payload, run_kernel  # noqa: E402


from tests.primitives.foreign_quad import PlanarQuads, Quad, QuadArrays, QuadData


def test_external_indexed_quads_nearest():
    primitive = PlanarQuads()
    face = np.array([[0, 0, 0], [3, 0, 0], [2, 2, 0], [0, 2, 0]], np.float32)
    vertices = np.vstack((face + [10, 0, 0], face))
    raw = QuadArrays(jnp.asarray(vertices, jnp.float32), jnp.arange(8, dtype=jnp.int32).reshape(2, 4))
    built_index = bvh.build(primitive, raw, config=Config(leaf_size_threshold=1), builder="lbvh")
    tree, data = built_index.data
    np.testing.assert_array_equal(tree.prim_ids, [1, 0])
    with pytest.raises(TypeError, match="RegionIntersectionPolicy"):
        region.bind(built_index.spec)
    with pytest.raises(TypeError, match="RayIteratorOps"):
        bind_rays(built_index.spec)

    # Interior at its cap, slanted edge, corner and the same interior just outside its cap.
    queries = np.array([[[11, 1, 2], [3, 2, 0]], [[-1, -1, 1], [11, 1, 2]]], np.float32)
    caps = np.array([[2, 1], [2, np.nextafter(np.float32(2), np.float32(0))]], np.float32)
    nearest = bind_nearest(built_index.spec, Euclidean())

    def scalar(q, cap):
        return nearest(built_index.data, q, cap)

    point, distance, index, status = jax.jit(jax.vmap(jax.vmap(scalar)))(queries, caps)
    np.testing.assert_allclose(point, [[[11, 1, 0], [2.2, 1.6, 0]], [[0, 0, 0], [0, 0, 0]]])
    np.testing.assert_allclose(distance, [[2, np.sqrt(.8)], [np.sqrt(3), np.inf]])
    np.testing.assert_array_equal(index, [[0, 1], [1, -1]])
    np.testing.assert_array_equal(status, [[1, 1], [1, 0]])

    radius = bind_radius(built_index.spec, mode="count")
    count, radius_status = jax.jit(radius)(built_index.data, queries, caps)
    np.testing.assert_array_equal(count, [[1, 1], [1, 0]])
    np.testing.assert_array_equal(radius_status, status)
    closest, count_within = nearest.device, radius.device

    @wp.kernel(module="unique", enable_backward=False)
    def caller(tree: DeviceTree, geometry: QuadData, results: wp.array(dtype=int)):
        query = wp.vec3(11., 1., 2.)
        point, distance, index, status = wp.static(closest)(query, 2., tree, geometry)
        count, radius_status = wp.static(count_within)(query, 2., tree, geometry)
        results[0] = index
        results[1] = count
        results[2] = radius_status

    device = wp.device_from_jax(jax.devices()[0])
    args = [device_payload(DeviceTree, tree, device), device_payload(QuadData, data, device)]
    results, = run_kernel(caller, 1, args, [(3, int)], queries=(nearest, radius), device=device)
    np.testing.assert_array_equal(results, [0, 1, 1])


@wp.func
def uniform_parallelogram(quad: Quad, uv: wp.vec2):
    u, v = quad[1] - quad[0], quad[3] - quad[0]
    normal = wp.cross(u, v)
    return quad[0] + uv[0]*u + uv[1]*v, wp.normalize(normal), 1.0/wp.length(normal)


def test_external_quad_boundary_sampling():
    class Core(NamedTuple):
        primitive_measure: jax.Array

    def prepare(data):
        a, b, _, d = jnp.moveaxis(data.corners[data.facets], 1, 0)
        return Core(jnp.linalg.norm(jnp.cross(b - a, d - a), axis=1))

    preparation = BoundaryPreparationOps(prepare,
        lambda core, src, tree, packed: Core(core.primitive_measure[tree.prim_ids]))
    measure = MeasureOps(uniform_parallelogram, lambda core: core.primitive_measure)
    source = QuadArrays(jnp.array([[0., 0., 0.], [2., 0., 0.], [3., 2., 0.], [1., 2., 0.]]),
                        jnp.array([[0, 1, 2, 3]], jnp.int32))
    index = bvh.build(PlanarQuads(), source)
    boundary = prepare_boundary(index, source, preparation=preparation, silhouettes=False)
    with pytest.raises(TypeError, match="ClassificationOps"):
        classification.bind(index.spec)
    sample = boundary_sample.bind(index.spec, measure)
    point, normal, pdf, face, status = jax.jit(sample)(
        prepare_boundary_sample(index.spec, boundary, measure), jnp.zeros(3), 10., jnp.array([0., .25, .75]))
    np.testing.assert_allclose(point, [1.25, 1.5, 0.])
    np.testing.assert_array_equal(normal, [0., 0., 1.])
    assert (float(pdf), int(face), int(status)) == (.25, 0, 1)


@pytest.mark.parametrize("device_name,builder", [("cpu", "sah"), ("cuda:0", "lbvh")],
                         ids=["cpu", "cuda:0"])
def test_external_native_quads_and_helper_edit(tmp_path, monkeypatch, device_name, builder):
    if device_name == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device required")
    from importlib import import_module
    pkg = tmp_path / ("isolated_quad_" + device_name.replace(":", "_"))
    shutil.copytree(Path(__file__).with_name("foreign_quad"), pkg, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.syspath_prepend(str(tmp_path))
    foreign = import_module(pkg.name)
    monkeypatch.delitem(sys.modules, pkg.name, raising=False)
    helper = pkg / "native" / "quad_helper.h"
    primitive = foreign.NativeQuads()
    QuadData, QuadArrays = foreign.QuadData, foreign.QuadArrays
    device = wp.get_device(device_name)
    jax_device = jax.devices("cuda" if device.is_cuda else "cpu")[0]
    with jax.default_device(jax_device):
        vertices = jnp.array([[0, 0, 0], [3, 0, 0], [2, 2, 0], [0, 2, 0]], dtype=jnp.float32)
        raw = QuadArrays(vertices, jnp.arange(4, dtype=jnp.int32).reshape(1, 4))
        index = bvh.build(primitive, raw, builder=builder)
        explicit_index = bvh.build(foreign.PlanarQuads(), raw, builder=builder)
    tree, data = index.data
    args = [device_payload(DeviceTree, tree, device), device_payload(QuadData, data, device)]
    nearest = bind_nearest(index.spec)
    knn = bind_knn(index.spec, 1, Euclidean(), return_points=True)
    assert bind_nearest(index.spec) is nearest
    explicit_spec = bvh.IndexSpec(foreign.PlanarQuads())
    explicit_metric = Euclidean.with_ops(primitive.euclidean)
    explicit_nearest = bind_nearest(explicit_spec, explicit_metric)
    closest, neighbors = nearest.device, knn.device

    @wp.kernel(module="unique", enable_backward=False)
    def caller(tree: DeviceTree, geometry: QuadData, out_nearest: wp.array(dtype=wp.vec3),
               out_scores: wp.array2d(dtype=float), out_points: wp.array2d(dtype=wp.vec3)):
        point, distance, index, status = wp.static(closest)(wp.vec3(1., 1., 2.), 10., tree, geometry)
        out_nearest[0] = point
        wp.static(neighbors)(wp.vec3(1., 1., 2.), 10., tree, geometry, out_scores, out_points, 0)

    def run_caller(queries):
        return run_kernel(caller, 1, args, [(1, wp.vec3), ((1, 1), float), ((1, 1), wp.vec3)],
                          queries=queries, device=device)

    def run_jax(nearest, knn):
        with jax.default_device(jax_device):
            point = jnp.array([[1., 1., 2.]], dtype=jnp.float32)
            found, distance, ids, status = jax.jit(nearest)(index.data, point)
            scores, neighbors, count, knn_status = jax.jit(knn)(index.data, point)
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(status, [1])
        np.testing.assert_array_equal(count, [1])
        np.testing.assert_array_equal(knn_status, [1])
        np.testing.assert_allclose(distance, scores[:, 0])
        return found, neighbors

    initial_point = [[1., 1., 0.]]
    changed_point = [[1.25, 1., 0.]]
    first, _, first_knn = run_caller((nearest, knn))
    np.testing.assert_allclose(first, initial_point)
    np.testing.assert_allclose(first_knn[:, 0], initial_point)
    found, neighbors_jax = run_jax(nearest, knn)
    np.testing.assert_allclose(found, initial_point)
    np.testing.assert_allclose(neighbors_jax[:, 0], initial_point)
    def run_explicit(query):
        with jax.default_device(jax_device):
            return jax.jit(query)(explicit_index.data, jnp.array([[1., 1., 2.]], dtype=jnp.float32))[0]

    np.testing.assert_allclose(run_explicit(explicit_nearest), initial_point)
    caller_hash = caller.module.get_module_hash()
    nearest_hash = nearest.kernel.module.get_module_hash()
    helper.write_text(helper.read_text().replace("0.0f", "0.25f"))

    # Reconfigure the same caller and rebind generated queries with the edited helper.
    second, _, second_knn = run_caller((nearest, knn))
    assert caller.module.get_module_hash() != caller_hash
    np.testing.assert_allclose(second, changed_point)
    np.testing.assert_allclose(second_knn[:, 0], changed_point)
    updated_nearest = bind_nearest(index.spec)
    updated_knn = bind_knn(index.spec, 1, Euclidean(), return_points=True)
    assert updated_nearest.kernel.module.get_module_hash() != nearest_hash
    found, neighbors_jax = run_jax(updated_nearest, updated_knn)
    np.testing.assert_allclose(found, changed_point)
    np.testing.assert_allclose(neighbors_jax[:, 0], changed_point)
    updated_explicit = bind_nearest(explicit_spec, explicit_metric)
    assert updated_explicit is not explicit_nearest
    np.testing.assert_allclose(run_explicit(updated_explicit), changed_point)
