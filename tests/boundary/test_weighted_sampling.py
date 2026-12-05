"""Weighted sampling with independent item layouts and analytic distributions."""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sengi.util.precision import CFP32, FP32
from sengi.warp.contracts import CapabilityFamily
import warp as wp

from sengi import bvh
from sengi.boundary.data import BoundaryPreparationOps
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.sampling import MeasureOps, SamplingMeta, prepare_boundary_sample
from sengi.bvh.device_tree import DeviceTree
from sengi.geometry.space import Space2
from sengi.primitives.planar_quads import PlanarQuads3
from sengi.primitives.segments import Segments2
from sengi.primitives.triangles import Triangles3
from sengi.queries.boundary_sample import RegionOps, bind
from sengi.warp.contracts import warp_struct
from sengi.util.headers import NativeHeaders
from tests.support._warp_device import device_payload, run_kernel


@warp_struct
class CenteredData:
    centers: wp.array(dtype=wp.vec2)
    tangents: wp.array(dtype=wp.vec2)
    half_lengths: wp.array(dtype=float)


@wp.struct
class CenteredItem:
    midpoint: wp.vec2
    direction: wp.vec2
    extent: float


class CenteredArrays(NamedTuple):
    centers: jax.Array
    tangents: jax.Array
    half_lengths: jax.Array


@wp.func
def _load(geometry: CenteredData, slot: int):
    return CenteredItem(geometry.centers[slot], geometry.tangents[slot], geometry.half_lengths[slot])


@wp.func
def _bounds(item: CenteredItem):
    extent = item.extent * wp.abs(item.direction)
    low, high = item.midpoint - extent, item.midpoint + extent
    return wp.vec3(low[0], low[1], 0.), wp.vec3(high[0], high[1], 0.)


@wp.func
def _sample(item: CenteredItem, uniforms: wp.vec2):
    # The normalized point parameter t has density t + 1/2 on [0, 1]. It stays
    # away from zero, so the reciprocal-PDF area estimate has finite variance.
    t = (wp.sqrt(1. + 8. * uniforms[0]) - 1.) * .5
    point = item.midpoint + ((2. * t - 1.) * item.extent) * item.direction
    normal = wp.vec2(item.direction[1], -item.direction[0])
    return point, normal, (t + .5) / (2. * item.extent)


@dataclass(frozen=True)
class CenteredSegments:
    space = Space2()
    data_type = CenteredData
    item_type = CenteredItem
    load = _load
    bounds_of_item = _bounds
    native = None
    measure = CapabilityFamily(lambda arithmetic: MeasureOps(_sample, lambda half_lengths: 2 * half_lengths))
    boundary_preparation = BoundaryPreparationOps(
        lambda source: source.half_lengths,
        lambda half_lengths, source, tree, geometry: half_lengths[tree.prim_ids],
    )

    def bounds(self, data):
        extent = data.half_lengths[:, None] * np.abs(np.asarray(data.tangents))
        return np.asarray(data.centers - extent), np.asarray(data.centers + extent)

    def pack(self, data, ids):
        return CenteredArrays(*(array[ids] for array in data))


@wp.func
def _valid(query: float, cap: float):
    return wp.isfinite(query) and wp.isfinite(cap) and cap >= 0.


@wp.func
def _overlaps(query: float, cap: float, lower: wp.vec3, upper: wp.vec3):
    return lower[0] <= query + cap


@wp.func
def _contains(query: float, cap: float, point: wp.vec2):
    return point[0] <= query + cap


def _draw_device(index, query, metadata, centers, caps, uniforms):
    primitive = index.spec.primitive
    Geometry, Vec, Query = primitive.data_type, primitive.space.point_type, query.region.query_type
    sample = query.device

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(tree: DeviceTree, geometry: Geometry, meta: SamplingMeta,
               centers: wp.array(dtype=Query), caps: wp.array(dtype=float),
               uniforms: wp.array(dtype=wp.vec3), point: wp.array(dtype=Vec),
               normal: wp.array(dtype=Vec), pdf: wp.array(dtype=float),
               ids: wp.array(dtype=int), status: wp.array(dtype=int)):
        i = wp.tid()
        p, n, d, slot, s = wp.static(sample)(centers[i], caps[i], uniforms[i], tree, geometry, meta)
        point[i] = p
        normal[i] = n
        pdf[i] = d
        ids[i] = slot
        status[i] = s

    device = wp.get_device("cuda:0") if wp.is_cuda_available() else wp.get_device("cpu")
    tree, geometry = index.data
    inputs = [device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device),
              device_payload(SamplingMeta, metadata, device),
              wp.array(centers, dtype=Query, device=device), wp.array(caps, dtype=float, device=device),
              wp.array(uniforms, dtype=wp.vec3, device=device)]
    specs = [(len(centers), dtype) for dtype in (Vec, Vec, float, int, int)]
    return run_kernel(kernel, len(centers), inputs, specs, queries=(query,), device=device)


@pytest.mark.parametrize("builder", ["sah", "lbvh"])
@pytest.mark.parametrize("kind", ["segments", "centered", "triangles", "quads"])
@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_sampling_layouts_and_launch_forms(builder, kind, arithmetic):
    if kind == "centered":
        primitive = CenteredSegments()
        source = CenteredArrays(jnp.array([[2., 0.], [0., 0.]]),
                                jnp.array([[1., 0.], [1., 0.]]), jnp.array([.5, 1.]))
    else:
        primitive, vertices = {
            "segments": (Segments2(), [[0., 0.], [1., 0.]]),
            "triangles": (Triangles3(), [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
            "quads": (PlanarQuads3(), [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]),
        }[kind]
        vertices = np.asarray(vertices, np.float32)
        corners = len(vertices)
        source = primitive.indexed(np.concatenate((vertices + 3, vertices)),
                                   np.arange(2 * corners).reshape(2, corners))
    index = bvh.build(primitive, source, builder=builder, config=bvh.Config(leaf_size_threshold=1))
    boundary = prepare_boundary(index, source, silhouettes=False)
    metadata = prepare_boundary_sample(index.spec, boundary, arithmetic=arithmetic)
    sampler = bind(index.spec, arithmetic=arithmetic)
    explicit = bind(index.spec, primitive.measure.specialize(arithmetic), arithmetic=arithmetic)
    centers = np.zeros((8, primitive.space.dimension), np.float32)
    caps = np.full(8, np.inf, np.float32)
    uniforms = np.random.default_rng(42).random((8, 3), dtype=np.float32)
    array = jax.jit(sampler)(metadata, centers, caps, uniforms)
    np.testing.assert_array_equal(array[-1], 1)
    assert set(np.asarray(array[-2])) == {0, 1}
    batched = jax.jit(jax.vmap(jax.vmap(explicit, in_axes=(None, 0, 0, 0)), in_axes=(None, 0, 0, 0)))(
        metadata, centers.reshape(2, 4, -1), caps.reshape(2, 4), uniforms.reshape(2, 4, 3))
    device = _draw_device(index, explicit, metadata, centers, caps, uniforms)
    for i, (expected, via_batch, via_device) in enumerate(zip(array, batched, device, strict=True)):
        np.testing.assert_array_equal(expected, via_batch.reshape(expected.shape))
        if i < 3:
            np.testing.assert_allclose(expected, via_device, rtol=2.0**-20, atol=2.0**-22)
        else:
            np.testing.assert_array_equal(expected, via_device)


@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_nonuniform_weighted_sampling_distribution(builder):
    # Source IDs are deliberately out of spatial order. The first two segments
    # by x share a leaf and compete with the rightmost leaf with twice its mass.
    primitive = CenteredSegments()
    starts = np.array([8., 0., 2.], np.float32)
    lengths = np.array([1., 1., 2.], np.float32)
    source = CenteredArrays(jnp.asarray(np.column_stack((starts + lengths / 2, starts * 0))),
                            jnp.tile(jnp.array([[1., 0.]]), (3, 1)), jnp.asarray(lengths / 2))
    index = bvh.build(primitive, source, builder=builder, config=bvh.Config(leaf_size_threshold=2))
    boundary = prepare_boundary(index, source, silhouettes=False)
    # A fixture-specific weight record with source weights [8, 1, 3].
    measure = MeasureOps(_sample, lambda _: np.array([8., 1., 3.])[np.asarray(index.data.tree.prim_ids)])
    metadata = prepare_boundary_sample(index.spec, boundary, measure)
    np.testing.assert_array_equal(np.sort(np.asarray(index.data.tree.node_leaf_count)), [0, 1, 2])
    np.testing.assert_array_equal(np.sort(np.asarray(metadata.node_weight)), [4., 8., 12.])
    region = RegionOps(wp.float32, (), _valid, _overlaps, _contains)
    sampler = bind(index.spec, measure, region)
    draws = 65_536
    uniforms = np.random.default_rng(203).random((draws, 3), dtype=np.float32)
    # The cutoff keeps half of the rightmost segment's length and 3/8 of its
    # mass under the conditional point distribution.
    point, normal, pdf, ids, status = map(np.asarray, jax.jit(sampler)(metadata, np.full(draws, 8., np.float32), .5, uniforms))
    np.testing.assert_array_equal(status, (ids >= 0).astype(np.int32))
    accepted = ids >= 0
    np.testing.assert_array_equal(ids[~accepted], -1)
    np.testing.assert_array_equal(pdf[~accepted], 0)
    np.testing.assert_array_equal(point[~accepted], 0.)
    np.testing.assert_array_equal(normal[~accepted], 0.)
    # Conditional mean and variance of t for the retained intervals [0, 1/2] and [0, 1].
    moments = {.5: (5 / 18, 13 / 648), 1.: (7 / 12, 11 / 144)}
    for face, mass in [(-1, 5 / 12), (0, .25), (1, 1 / 12), (2, .25)]:
        matches = ids == face
        count = np.count_nonzero(matches)
        assert abs(count - draws * mass) <= 5 * np.sqrt(draws * mass * (1 - mass)) + 1
        if face < 0:
            continue
        t = (np.sqrt(1. + 8. * uniforms[matches, 1].astype(np.float64)) - 1.) / 2.
        expected_point = starts[face] + t * lengths[face]
        tolerance = (2**-21) * (starts[face] + lengths[face])
        assert np.all(np.abs(point[matches, 0] - expected_point) <= tolerance)
        np.testing.assert_array_equal(point[matches, 1], 0.)
        np.testing.assert_array_equal(normal[matches], np.tile([0., -1.], (count, 1)))
        local_pdf = (t + .5) / lengths[face]
        expected_pdf = [2/3, 1/12, .25][face] * local_pdf
        assert np.all(np.abs(pdf[matches] - expected_pdf) <= (2**-20) * expected_pdf)
        limit = .5 if face == 0 else 1.
        assert np.all(t <= limit)
        mean, variance = moments[limit]
        assert abs(t.mean() - mean) <= 5 * np.sqrt(variance / count)
    estimate = np.zeros(draws, np.float64)
    estimate[accepted] = 1. / pdf[accepted].astype(np.float64)
    assert abs(estimate.mean() - 3.5) <= 5 * estimate.std(ddof=1) / np.sqrt(draws)

    # Equality at the cap is eligible. A root miss has exactly zero acceptance.
    deterministic = jnp.array([[.75, .375, 0.]], jnp.float32)
    point, _, _, ids, status = sampler(metadata, np.array([8.], np.float32), .5, deterministic)
    np.testing.assert_array_equal(np.asarray(point)[0], [8.5, 0.])
    np.testing.assert_array_equal(ids, 0)
    np.testing.assert_array_equal(status, 1)
    no_mass = sampler(metadata, np.full(draws, -1., np.float32), 0., uniforms)
    np.testing.assert_array_equal(no_mass[-1], 0)
    np.testing.assert_array_equal(no_mass[-2], -1)


@wp.func
def _small_pdf(item: CenteredItem, uniforms: wp.vec2):
    return item.midpoint, wp.vec2(0., -1.), float(2.350988701644575e-38)  # 2^-125


@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_empty_leaf_and_underflow_are_distinct(builder):
    primitive = CenteredSegments()
    source = CenteredArrays(jnp.array([[.5, 0.], [3., 0.]]),
                            jnp.tile(jnp.array([[1., 0.]]), (2, 1)), jnp.array([.5, 1.]))
    region = RegionOps(wp.float32, (), _valid, _overlaps, _contains)
    uniforms = jnp.array([0., .5, .5])
    for leaf_size, weights, cutoff, status in [
        (2, [0., 1.], 1., 0),
        (1, [2.**-30, 1.], 4., -1),
    ]:
        index = bvh.build(primitive, source, builder=builder, config=bvh.Config(leaf_size_threshold=leaf_size))
        boundary = prepare_boundary(index, source, silhouettes=False)
        measure = MeasureOps(_small_pdf, lambda _: np.asarray(weights)[np.asarray(index.data.tree.prim_ids)])
        metadata = prepare_boundary_sample(index.spec, boundary, measure)
        query = bind(index.spec, measure, region)
        point, normal, pdf, ids, statuses = query(metadata, cutoff, 0., uniforms)
        np.testing.assert_array_equal(point, 0.)
        np.testing.assert_array_equal(normal, 0.)
        np.testing.assert_array_equal(pdf, 0.)
        np.testing.assert_array_equal(ids, -1)
        np.testing.assert_array_equal(statuses, status)


@wp.func
def _contains3(query: float, cap: float, point: wp.vec3):
    return point[0] <= query + cap


def test_weighted_quad_sampling_distribution():
    primitive = PlanarQuads3()
    starts = np.array([8., 0., 2.], np.float32)
    widths = np.array([1., 1., 2.], np.float32)
    unit = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], np.float32)
    corners = np.broadcast_to(unit, (len(starts), *unit.shape)).copy()
    corners[:, :, 0] = starts[:, None] + widths[:, None] * unit[:, 0]
    source = primitive.indexed(corners.reshape(-1, 3), np.arange(corners.size // 3).reshape(-1, 4))
    index = bvh.build(primitive, source, config=bvh.Config(leaf_size_threshold=2))
    boundary = prepare_boundary(index, source, silhouettes=False)
    measure = MeasureOps(
        primitive.measure.specialize(FP32).sample, lambda _: np.array([8., 1., 3.])[np.asarray(index.data.tree.prim_ids)],
        primitive.measure.specialize(FP32).native,
    )
    metadata = prepare_boundary_sample(index.spec, boundary, measure)
    np.testing.assert_array_equal(np.sort(np.asarray(metadata.node_weight)), [4., 8., 12.])
    region = RegionOps(wp.float32, (), _valid, _overlaps, _contains3)
    sampler = bind(index.spec, measure, region)
    draws = 65_536
    uniforms = np.random.default_rng(42).random((draws, 3), dtype=np.float32)
    point, normal, pdf, ids, status = map(
        np.asarray, jax.jit(sampler)(metadata, np.full(draws, 8., np.float32), .5, uniforms))
    accepted = ids >= 0
    np.testing.assert_array_equal(status, accepted.astype(np.int32))
    np.testing.assert_array_equal(ids[~accepted], -1)
    np.testing.assert_array_equal(pdf[~accepted], 0.)
    for face, mass in [(-1, 1/3), (0, 1/3), (1, 1/12), (2, .25)]:
        matches = ids == face
        count = np.count_nonzero(matches)
        assert abs(count - draws * mass) <= 5 * np.sqrt(draws * mass * (1 - mass)) + 1
        if face < 0:
            continue
        width = .5 if face == 0 else widths[face]
        coordinates = point[matches] - np.array([starts[face], 0., 0.])
        assert np.all(coordinates[:, :2] >= 0.)
        assert np.all(coordinates[:, :2] <= [width, 1.])
        assert np.all(np.abs(coordinates.mean(axis=0)[:2] - np.array([width, 1.]) / 2)
                      <= 5 * np.array([width, 1.]) / np.sqrt(12 * count))
        np.testing.assert_array_equal(coordinates[:, 2], 0.)
        np.testing.assert_array_equal(normal[matches], np.tile([0., 0., 1.], (count, 1)))
        np.testing.assert_allclose(pdf[matches], [2/3, 1/12, 1/8][face], rtol=2**-23)
    estimate = np.zeros(draws, np.float64)
    estimate[accepted] = 1. / pdf[accepted].astype(np.float64)
    assert abs(estimate.mean() - 3.5) <= 5 * estimate.std(ddof=1) / np.sqrt(draws)


@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_native_region_reaches_array_and_device_samplers(tmp_path, builder):
    header = tmp_path / "sample_cutoff.h"
    header.write_text("CUDA_CALLABLE inline bool below_cutoff(float x, float cap) { return x <= cap; }\n")
    native = NativeHeaders((tmp_path,), (header.name,))

    @wp.func_native("return below_cutoff(lower[0], query + cap);")
    def overlaps(query: float, cap: float, lower: wp.vec3, upper: wp.vec3) -> bool: ...

    @wp.func_native("return below_cutoff(point[0], query + cap);")
    def contains(query: float, cap: float, point: wp.vec2) -> bool: ...

    primitive = Segments2()
    source = primitive.indexed(np.array([[0., 0.], [1., 0.], [3., 0.], [4., 0.]], np.float32),
                               np.array([[0, 1], [2, 3]]))
    index = bvh.build(primitive, source, builder=builder, config=bvh.Config(leaf_size_threshold=1))
    boundary = prepare_boundary(index, source, silhouettes=False)
    metadata = prepare_boundary_sample(index.spec, boundary)
    region = RegionOps(wp.float32, (), _valid, overlaps, contains, native)
    sampler = bind(index.spec, primitive.measure.specialize(FP32), region)
    draws = 64
    uniforms = np.random.default_rng(7).random((draws, 3), dtype=np.float32)
    centers, caps = np.full(draws, 1., np.float32), np.full(draws, .5, np.float32)
    array = jax.jit(sampler)(metadata, centers, caps, uniforms)
    # Only the left segment can contain a point at or below x = 1.5.
    np.testing.assert_array_equal(np.unique(np.asarray(array[-2])), [0])
    np.testing.assert_array_equal(array[-1], 1)
    device = _draw_device(index, sampler, metadata, centers, caps, uniforms)
    for expected, via_device in zip(array, device, strict=True):
        np.testing.assert_array_equal(expected, via_device)
