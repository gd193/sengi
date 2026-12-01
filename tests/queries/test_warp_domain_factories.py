"""Boundary events, broad-phase overlap and multi-root custom primitives."""
from collections import namedtuple
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi import bvh
from sengi.geometry.space import Space2, Space3
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.sampling import MeasureOps, prepare_boundary_sample
from sengi.boundary.data import BoundaryData
from sengi.warp.contracts import Ray, warp_struct  # noqa: E402

from sengi.boundary.classification import ClassificationOps  # noqa: E402
from sengi.queries.boundary_sample import bind as bind_boundary_sample
from sengi.queries.domain import RayIteratorOps  # noqa: E402
from sengi.queries.classification import bind as bind_classification  # noqa: E402
from sengi.queries.overlap import bind as bind_overlap  # noqa: E402
from sengi.primitives.points import Points2, Points3
from sengi.primitives.segments import Segments2
from sengi.primitives.triangles import Triangles3
from sengi.queries.rays import bind as bind_rays


@warp_struct
class SphereData:
    centers: wp.array(dtype=wp.vec3)
    radii: wp.array(dtype=wp.float32)


@wp.func
def _sphere_load(data: SphereData, slot: int):
    p = data.centers[slot]
    return wp.vec4(p[0], p[1], p[2], data.radii[slot])


@wp.func
def _sphere_bounds(item: wp.vec4):
    center = wp.vec3(item[0], item[1], item[2])
    return center-wp.vec3(item[3]), center+wp.vec3(item[3])


@dataclass(frozen=True)
class Spheres:
    native: None = None
    space: Space3 = Space3()
    data_type: object = SphereData
    item_type = wp.vec4
    load: object = _sphere_load
    bounds_of_item: object = _sphere_bounds

    def bounds(self, data):
        return np.asarray(data.centers)-np.asarray(data.radii)[:, None], np.asarray(data.centers)+np.asarray(data.radii)[:, None]

    def pack(self, data, ids):
        return type(data)(*(v[ids] for v in data))


@wp.func
def _circle_bounds(item: wp.vec4):
    center = wp.vec3(item[0], item[1], 0.0)
    extent = wp.vec3(item[3], item[3], 0.0)
    return center-extent, center+extent


@dataclass(frozen=True)
class Circles(Spheres):
    space: Space2 = Space2()
    bounds_of_item: object = _circle_bounds

    def pack(self, data, ids):
        centers = self.space.embed_points_np(np.asarray(data.centers))
        return type(data)(jnp.asarray(centers)[ids], data.radii[ids])


@wp.func
def _sphere_next(ray: Ray, minimum: float, maximum: float,
                 data: SphereData, slot: int, state: int, half_open: bool, store_times: bool):
    origin, direction = ray.origin, ray.direction
    view = origin-data.centers[slot]
    a, b = wp.dot(direction, direction), wp.dot(view, direction)
    discriminant = b*b-a*(wp.dot(view, view)-data.radii[slot]*data.radii[slot])
    cursor = state+0
    if discriminant < 0.0:
        return 2, 0.0, 0
    while cursor < 2:
        sign = wp.where(cursor == 0, -1.0, 1.0)
        t = (-b+sign*wp.sqrt(discriminant))/a
        cursor += 1
        if discriminant == 0.0:
            cursor = 2
        if minimum <= t and t <= maximum:
            return cursor, t, 1
    return 2, 0.0, 0


@wp.struct
class Cursor:
    index: wp.int32


@wp.func
def _sphere_next_struct(ray: Ray, minimum: float, maximum: float,
                        data: SphereData, slot: int, state: Cursor, half_open: bool, store_times: bool):
    index, t, flag = _sphere_next(ray, minimum, maximum, data, slot, state.index, half_open, store_times)
    next_state = Cursor()
    next_state.index = index
    return next_state, t, flag


@warp_struct
class SphereDomain:
    closed: wp.array(dtype=wp.int32)


@wp.func
def _sphere_valid(meta: SphereDomain):
    return meta.closed[0] != 0


@wp.func
def _sphere_event(point: wp.vec3, data: SphereData, slot: int, original: int, meta: SphereDomain):
    view = point-data.centers[slot]
    value = wp.dot(view, view)-data.radii[slot]*data.radii[slot]
    if value == 0.0:
        return 2
    return wp.int32(value < 0.0)


@wp.func
def _circle_event(point: wp.vec2, data: SphereData, slot: int, original: int, meta: SphereDomain):
    return _sphere_event(wp.vec3(point[0], point[1], 0.0), data, slot, original, meta)


def _sphere_tree():
    Data = namedtuple("SphereArrays", ["centers", "radii"])
    primitive = Spheres()
    return bvh.build(primitive, Data(jnp.zeros((1, 3)), jnp.ones(1)))


def test_warp_custom_overlap_factory():
    index = _sphere_tree()
    lower = jnp.array([[0., 0, 0], [10., 10, 10], [jnp.nan, 0, 0], [2., 2, 2]])
    upper = jnp.array([[0., 0, 0], [11., 11, 11], [1., 1, 1], [1., 1, 1]])
    hit, status = jax.jit(bind_overlap(index.spec))(index.data, lower, upper)
    np.testing.assert_array_equal(hit, [True, False, False, False])
    np.testing.assert_array_equal(status, [1, 0, -1, -1])


@pytest.mark.parametrize("dimension", [2, 3])
def test_warp_classification_factory_boundary_events(dimension):
    if dimension == 2:
        primitive = Segments2()
        vertices = np.array([[-1., -1], [1., -1], [1., 1], [-1., 1]], np.float32)
        indices = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], np.int32)
        data = primitive.indexed(vertices, indices)
        points = [[0, 0], [-2, 1], [0, 1], [1, 1], [np.nextafter(np.float32(1), np.float32(np.inf)), 0]]
    else:
        import trimesh
        mesh = trimesh.creation.box(extents=[2., 2., 2.])
        primitive = Triangles3()
        data = primitive.indexed(mesh.vertices, mesh.faces)
        points = [[0, 0, 0], [-2, 1, 1], [0, 1, 0], [1, 1, 1], [np.nextafter(np.float32(1), np.float32(np.inf)), 0, 0]]
    with pytest.raises(TypeError, match="ClassificationOps"):
        bind_classification(bvh.IndexSpec(primitive), policy=object())
    with pytest.raises(TypeError, match="ClassificationOps"):
        bind_classification(bvh.IndexSpec((Points2() if dimension == 2 else Points3())))
    index = bvh.build(primitive, data)
    boundary = prepare_boundary(index, data, silhouettes=False)
    points = jnp.asarray(points, jnp.float32)
    query = jax.jit(bind_classification(index.spec, stack_capacity=32))
    sign, status = query(boundary, points)
    np.testing.assert_array_equal(sign, [-1, 1, 0, 0, 1])
    np.testing.assert_array_equal(status, 1)
    invalid = replace(boundary, core=boundary.core._replace(closed=jnp.array([0], jnp.int32)))
    sign, status = query(invalid, points)
    assert np.isnan(sign).all()
    np.testing.assert_array_equal(status, -1)


def test_warp_custom_multi_root_events_and_tangent_classification():
    index = _sphere_tree()
    ops = RayIteratorOps(state_type=wp.int32, next_hit=_sphere_next)
    origins = jnp.array([[-2., 0, 0], [0., 0, 0], [-2., 1, 0]])
    directions = jnp.broadcast_to(jnp.array([1., 0, 0]), origins.shape)
    structured = RayIteratorOps(state_type=Cursor, next_hit=_sphere_next_struct)
    np.testing.assert_array_equal(bind_rays(index.spec, "count", ops=structured)(index.data, origins, directions)[0], [2, 1, 1])
    count = bind_rays(index.spec, "count", ops=ops)
    np.testing.assert_array_equal(count(index.data, origins, directions)[0], [2, 1, 1])
    np.testing.assert_array_equal(count(index.data, origins, directions, min_t=-jnp.inf)[0], [2, 2, 1])
    all_hits = bind_rays(index.spec, "all", ops=ops)
    times, ids, total, status = all_hits(index.data, origins[:1], directions[:1], max_hits=1)
    np.testing.assert_array_equal([total, status], [[2], [-2]])
    assert np.isfinite(times).all() and np.all(np.asarray(ids) == 0)
    times, _, total, status = all_hits(index.data, origins[:1], directions[:1], max_hits=2)
    np.testing.assert_array_equal(times, [[1., 3.]])
    np.testing.assert_array_equal([total, status], [[2], [1]])
    np.testing.assert_array_equal(count(index.data, origins[:1], directions[:1], 1., min_t=1.)[0], 1)
    np.testing.assert_array_equal(count(index.data, origins, directions, exclude_face=0)[0], 0)
    first = bind_rays(index.spec, "first", ops=ops)(index.data, origins, directions)
    np.testing.assert_array_equal(first[0], [1., 1., 2.])
    np.testing.assert_array_equal(bind_rays(index.spec, "any", ops=ops)(index.data, origins, directions)[0], True)
    Meta = namedtuple("SphereDomainData", ["closed"])
    policy = ClassificationOps(SphereDomain, _sphere_valid, _sphere_event)
    sign, status = bind_classification(index.spec, policy)(BoundaryData(index.data, Meta(jnp.array([1], jnp.int32)), None), origins)
    np.testing.assert_array_equal(sign, [1., -1., 1.])
    np.testing.assert_array_equal(status, 1)

def test_planar_external_layout_uses_space_operations():
    Data = namedtuple("CircleArrays", ["centers", "radii"])
    circles = Circles()
    source = Data(jnp.array([[0., 0.], [5., 0.]], jnp.float32), jnp.array([1., 1.], jnp.float32))
    index = bvh.build(circles, source, config=bvh.Config(leaf_size_threshold=1))
    origins = jnp.array([[-2., 0.], [0., 0.], [-2., 1.], [-2., 2.]])
    directions = jnp.broadcast_to(jnp.array([1., 0.]), origins.shape)
    ops = RayIteratorOps(state_type=wp.int32, next_hit=_sphere_next)
    query = bind_rays(index.spec, "first", ops=ops, exclude=True)
    time, ids, hit, status = jax.jit(query)(
        index.data, origins, directions, 1., exclude_face=-1,
    )
    np.testing.assert_array_equal(time, [1, 1, 1, 1])
    np.testing.assert_array_equal(ids, [0, 0, -1, -1])
    np.testing.assert_array_equal(hit, [1, 1, 0, 0])
    np.testing.assert_array_equal(status, [1, 1, 0, 0])

    Meta = namedtuple("CircleDomainData", ["closed"])
    meta = BoundaryData(index.data, Meta(jnp.array([1], jnp.int32)), None)
    policy = ClassificationOps(SphereDomain, _sphere_valid, _circle_event)
    points = jnp.array([[0., 0.], [0., 1.], [-2., 2.]])
    sign, status = jax.jit(bind_classification(index.spec, policy))(meta, points)
    np.testing.assert_array_equal(sign, [-1, 0, 1])
    np.testing.assert_array_equal(status, 1)

    @wp.func
    def sample_circle(item: wp.vec4, uniforms: wp.vec2):
        angle = 6.283185307179586*uniforms[0]
        normal = wp.vec2(wp.cos(angle), wp.sin(angle))
        return wp.vec2(item[0], item[1])+item[3]*normal, normal, 1.0/(6.283185307179586*item[3])

    Core = namedtuple("CircleSamplingCore", ["primitive_measure"])
    measure = MeasureOps(sample_circle, lambda core: core.primitive_measure)
    sampling = prepare_boundary_sample(index.spec, BoundaryData(index.data, Core(2*np.pi*source.radii), None), measure)
    sample = jax.jit(bind_boundary_sample(index.spec, measure))
    point, normal, pdf, ids, status = sample(
        sampling, jnp.array([[0., 0.], [-3., 0.]]), 1., jnp.array([0.2, 0., 0.]),
    )
    np.testing.assert_array_equal(point, [[1., 0.], [0., 0.]])
    np.testing.assert_array_equal(normal, [[1., 0.], [0., 0.]])
    np.testing.assert_allclose(pdf, [1/(2*np.pi), 0.])
    np.testing.assert_array_equal(ids, [0, -1])
    np.testing.assert_array_equal(status, [1, 0])
