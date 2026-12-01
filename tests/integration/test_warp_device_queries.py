"""Public query functions compose inside caller-owned Warp kernels."""

import ctypes
from types import SimpleNamespace

from sengi import bvh
import jax
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from benchmarks.adapters.sengi import prepare, prepare_boundary  # noqa: E402
from benchmarks.workloads import builtin_geometry  # noqa: E402
from sengi.bvh.device_tree import DeviceTree, pack_built_tree, validate_device_tree
from sengi.bvh.tree import BVHPayload
from sengi.metrics.nearest import Euclidean
from sengi.primitives.points.types import PointItem3
from sengi.primitives.points import Points3
from sengi.primitives.segments import Segments2
from sengi.warp.arrays import pack_device_payload_array, validate_device_array, validate_device_payload
from sengi.warp.contracts import warp_struct
from sengi.warp.device import configure_query_kernel
from sengi.warp.launch import struct_arrays
from sengi.queries.boundary_sample import bind as bind_boundary_sample
from sengi.queries.classification import bind as bind_classification
from sengi.queries.knn import bind as bind_knn
from sengi.queries.nearest import bind as bind_nearest
from sengi.queries.overlap import bind as bind_overlap
from sengi.queries.rays import bind as bind_rays
from sengi.queries.rays import validate_all_hit_outputs
from sengi.queries.robin_radius import bind as bind_robin_radius
from sengi.queries.silhouette import bind as bind_silhouette
from sengi.queries.star_radius import bind as bind_star_radius
from sengi.boundary.sampling import prepare_boundary_sample
from sengi.boundary.robin import prepare_robin
from tests.support._warp_device import device_payload  # noqa: E402


def _device():
    return wp.device_from_jax(jax.devices()[0])


@pytest.mark.parametrize("array_of_structs", [False, True])
def test_device_nearest_requires_contiguous_payload(array_of_structs):
    primitive = Points3()
    index = bvh.build(primitive, primitive.data([[0., 0., 0.], [10., 0., 0.]]))
    tree, geometry = index.data
    query = bind_nearest(index.spec, Euclidean())
    nearest = query.device
    Geometry = primitive.data_type
    KernelGeometry = wp.array[Geometry] if array_of_structs else Geometry
    device = _device()

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(tree: DeviceTree, payload: KernelGeometry, ids: wp.array[wp.int32],
               distances: wp.array[wp.float32]):
        if wp.static(array_of_structs):
            geometry = payload[0]
        else:
            geometry = payload
        point, distance, index, status = wp.static(nearest)(wp.vec3(10., 0., 0.), wp.inf, tree, geometry)
        ids[0] = index
        distances[0] = distance

    packed_tree = device_payload(DeviceTree, tree, device)
    if not array_of_structs:
        nodes = packed_tree.packed_nodes
        backing = wp.empty(nodes.size * 4 + 1, dtype=wp.float32, device=device)
        packed_tree.packed_nodes = wp.array(ptr=backing.ptr + 4, shape=nodes.shape,
                                            dtype=wp.vec4, device=device)
        assert packed_tree.packed_nodes.is_contiguous
        with pytest.raises(ValueError, match="16-byte aligned"):
            validate_device_tree(packed_tree, device=device)
        packed_tree.packed_nodes = wp.empty((nodes.shape[0], 4), dtype=wp.vec4, device=device)[:, ::2]
        with pytest.raises(ValueError, match=r"packed_nodes must be a contiguous Warp array"):
            validate_device_tree(packed_tree, device=device)
        packed_tree.packed_nodes = wp.empty((1, 1), dtype=wp.vec4, device=device)
        with pytest.raises(ValueError, match="packed_nodes must have shape"):
            validate_device_tree(packed_tree, device=device)
        packed_tree.packed_nodes = nodes
        left = packed_tree.node_left
        packed_tree.node_left = wp.empty(left.shape[0] + 1, dtype=wp.int32, device=device)
        with pytest.raises(ValueError, match="node_left must have shape"):
            validate_device_tree(packed_tree, device=device)
        packed_tree.node_left = left
        validate_device_tree(packed_tree, device=device)
    payload = Geometry()
    interleaved = np.empty((4, 3), dtype=np.float32)
    interleaved[::2] = np.asarray(geometry.a)
    interleaved[1::2] = -100.
    payload.a = wp.array(interleaved, dtype=wp.vec3, device=device)[::2]
    with pytest.raises(ValueError, match=r"payload\.a must be a contiguous Warp array"):
        validate_device_payload(payload, Geometry, device=device)
    with pytest.raises(ValueError, match="a must be a contiguous Warp array"):
        struct_arrays(payload, Geometry)
    with pytest.raises(ValueError, match="output must be a contiguous Warp array"):
        validate_device_array(wp.empty(4, dtype=wp.int32, device=device)[::2], "output")
    if array_of_structs:
        with pytest.raises(ValueError, match=r"payload\.a must be a contiguous Warp array"):
            pack_device_payload_array([payload], Geometry, device=device)

    payload.a = payload.a.contiguous()
    validate_device_payload(payload, Geometry, device=device)
    geometry_arg = pack_device_payload_array([payload], Geometry, device=device) if array_of_structs else payload
    configure_query_kernel(kernel, query)
    ids = wp.empty(1, dtype=wp.int32, device=device)
    distances = wp.empty(1, dtype=wp.float32, device=device)
    wp.launch(kernel, 1, inputs=[packed_tree, geometry_arg], outputs=[ids, distances], device=device)
    np.testing.assert_array_equal(ids.numpy(), [1])
    np.testing.assert_array_equal(distances.numpy(), [0.])


def test_validate_nested_payload_with_opaque_native_field():
    class Opaque(ctypes.Structure):
        _fields_ = [("pointer", ctypes.POINTER(ctypes.c_float))]

    wp.build_experimental.add_native_type(Opaque, native_name="SengiValidationOpaque")

    @warp_struct
    class Nested:
        values: wp.array[wp.float32]

    @warp_struct
    class Payload:
        nested: Nested
        opaque: Opaque

    device = _device()
    value = Payload()
    with pytest.raises(ValueError, match=r"payload\.nested\.values"):
        validate_device_payload(value, Payload, device=device)
    with pytest.raises(ValueError, match=r"payload\.nested\.values"):
        pack_device_payload_array([value], Payload, device=device)
    if device.is_cuda:
        value.nested.values = wp.empty(1, dtype=wp.float32, device="cpu")
        with pytest.raises(ValueError, match=r"payload\.nested\.values is on cpu"):
            pack_device_payload_array([value], Payload, device=device)
    # Warp's struct setter rejects the rank mismatch before Sengi can inspect it.
    matrix = wp.empty((1, 1), dtype=wp.float32, device=device)
    wrong_rank = SimpleNamespace(nested=SimpleNamespace(values=matrix))
    with pytest.raises(ValueError, match=r"payload\.nested\.values must match its declared Warp array type"):
        validate_device_payload(wrong_rank, Payload, device=device)
    value.nested.values = wp.empty(1, dtype=wp.float32, device=device)
    validate_device_payload(value, Payload, device=device)


def test_device_knn_requires_concrete_contiguous_output():
    device = _device()
    if not device.is_cuda:
        pytest.skip("CUDA array interface requires a CUDA device")
    primitive = Points3()
    index = bvh.build(primitive, primitive.data([[0., 0., 0.], [10., 0., 0.]]))
    tree, geometry = index.data
    query = bind_knn(index.spec, 2, Euclidean())
    knn = query.device
    Geometry = primitive.data_type

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(tree: DeviceTree, geometry: Geometry, distances: wp.array2d[wp.float32],
               ids: wp.array2d[wp.int32]):
        count, status = wp.static(knn)(wp.vec3(0.), wp.inf, tree, geometry, distances, ids, 0)

    class ExternalOutput:
        def __init__(self, value):
            self.value = value
            self.__cuda_array_interface__ = value.__cuda_array_interface__

        def __len__(self):
            return len(self.value)

    strided = wp.empty((1, 4), dtype=wp.int32, device=device)[:, ::2]
    external = ExternalOutput(strided)
    with pytest.raises(ValueError, match="ids must be a contiguous Warp array"):
        validate_device_array(external, "ids")
    view = wp.array(external, dtype=wp.int32, device=device, copy=False)
    with pytest.raises(ValueError, match="ids must be a contiguous Warp array"):
        validate_device_array(view, "ids")

    backing = wp.empty(9, dtype=wp.uint8, device=device)
    unaligned = wp.array(ptr=backing.ptr + 1, shape=(1, 2), dtype=wp.int32, device=device)
    with pytest.raises(ValueError, match="naturally aligned base address"):
        validate_device_array(unaligned, "ids", device=device)
    ids = wp.empty((1, 4), dtype=wp.int32, device=device)[:, :2]
    assert not ids.is_contiguous
    validate_device_array(ids, "ids", device=device)
    distances = wp.empty((1, 2), dtype=wp.float32, device=device)
    configure_query_kernel(kernel, query)
    wp.launch(kernel, 1, inputs=[device_payload(DeviceTree, tree, device),
                                 device_payload(Geometry, geometry, device)],
              outputs=[distances, ids], device=device)
    np.testing.assert_array_equal(ids.numpy(), [[0, 1]])
    np.testing.assert_array_equal(distances.numpy(), [[0., 10.]])


@wp.func
def _weighted(query: wp.vec3, item: wp.vec3):
    delta = query - item
    return item, delta[0] * delta[0] + 2.0 * delta[1] * delta[1] + 4.0 * delta[
        2
    ] * delta[2]


@wp.func
def _weighted_item(query: wp.vec3, item: PointItem3):
    return _weighted(query, item.a)


@wp.func
def _bound(query: wp.vec3, lower: wp.vec3, upper: wp.vec3):
    delta = wp.max(lower - query, wp.max(query - upper, wp.vec3(0.0)))
    return delta[0] * delta[0] + 2.0 * delta[1] * delta[1] + 4.0 * delta[2] * delta[2]


@pytest.mark.parametrize("k", [4, 16, 64, 65])
@pytest.mark.parametrize("coordinates", [False, True])
def test_nearest_and_static_knn_inside_custom_kernel(k, coordinates, tmp_path):
    primitive = Points3()
    rng = np.random.default_rng(92)
    index = bvh.build(
        primitive, primitive.data(rng.normal(size=(80, 3)).astype(np.float32))
    )
    tree, geometry = index.data
    queries = np.array(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [100.0, 0.0, 0.0], [np.nan, 0.0, 0.0]],
        np.float32,
    )
    cap = 20.0
    nearest = bind_nearest(index.spec, evaluate=_weighted_item, lower_bound=_bound)
    knn = bind_knn(
        index.spec,
        k,
        evaluate=_weighted_item,
        lower_bound=_bound,
        return_points=coordinates,
    )
    other = bind_knn(index.spec, 3, Euclidean())
    nearest_fn, knn_fn, other_fn = nearest.device, knn.device, other.device
    Geometry = primitive.data_type
    Output = wp.vec3 if coordinates else wp.int32

    @wp.func
    def evaluate(
        point: wp.vec3,
        tree: DeviceTree,
        geometry: Geometry,
        values: wp.array2d(dtype=float),
        neighbors: wp.array2d(dtype=Output),
        other_values: wp.array2d(dtype=float),
        other_ids: wp.array2d(dtype=int),
        row: int,
    ):
        closest, distance, item, nearest_status = wp.static(nearest_fn)(
            point, cap, tree, geometry
        )
        count, status = wp.static(knn_fn)(
            point, cap, tree, geometry, values, neighbors, row
        )
        _, _ = wp.static(other_fn)(
            point, cap, tree, geometry, other_values, other_ids, row
        )
        # Consume the scalar result in the same kernel, with no intermediate array.
        return closest * 2.0, distance, item, nearest_status, count, status

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        tree: DeviceTree,
        geometry: Geometry,
        points: wp.array(dtype=wp.vec3),
        values: wp.array2d(dtype=float),
        neighbors: wp.array2d(dtype=Output),
        other_values: wp.array2d(dtype=float),
        other_ids: wp.array2d(dtype=int),
        closest: wp.array(dtype=wp.vec3),
        distances: wp.array(dtype=float),
        ids: wp.array(dtype=int),
        near_status: wp.array(dtype=int),
        counts: wp.array(dtype=int),
        statuses: wp.array(dtype=int),
    ):
        row = wp.tid()
        p, d, i, ns, count, status = evaluate(
            points[row], tree, geometry, values, neighbors, other_values, other_ids, row
        )
        closest[row] = p
        distances[row] = d
        ids[row] = i
        near_status[row] = ns
        counts[row] = count
        statuses[row] = status

    header = tmp_path / "user_query.h"
    header.write_text("#pragma once\nnamespace user_query { constexpr int value=7; }\n")
    own = wp.ModuleBuildOptions(
        extra_cpu_include_dirs=[tmp_path],
        extra_cuda_include_dirs=[tmp_path],
        extra_cpu_preamble='#include "user_query.h"',
        extra_cuda_preamble='#include "user_query.h"',
        extra_build_dependencies=[header],
    )
    wp.set_module_options(
        {"extra_build_options": own, "fast_math": False}, module=kernel.module
    )
    caller_unroll = wp.get_module_options(kernel.module)["max_unroll"]
    configure_query_kernel(kernel, nearest, knn, other)
    first = kernel.module.get_module_hash()
    configure_query_kernel(kernel, nearest, knn, other)
    assert first == kernel.module.get_module_hash()
    configured = wp.get_module_options(kernel.module)
    assert not configured["fast_math"]
    assert header in configured["extra_build_options"].extra_build_dependencies
    assert (
        '#include "user_query.h"'
        in configured["extra_build_options"].extra_cuda_preamble
    )
    assert configured["max_unroll"] == caller_unroll

    device = _device()
    dt, dg = device_payload(DeviceTree, tree, device), device_payload(Geometry, geometry, device)
    points = wp.array(queries, dtype=wp.vec3, device=device)
    outs = [
        wp.empty((4, k), dtype=float, device=device),
        wp.empty((4, k), dtype=Output, device=device),
        wp.empty((4, 3), dtype=float, device=device),
        wp.empty((4, 3), dtype=int, device=device),
        wp.empty(4, dtype=wp.vec3, device=device),
        wp.empty(4, dtype=float, device=device),
        *[wp.empty(4, dtype=int, device=device) for _ in range(4)],
    ]
    wp.launch(kernel, dim=4, inputs=[dt, dg, points], outputs=outs, device=device)
    expected = knn(index.data, queries, cap)
    for actual, reference in zip(
        [outs[0], outs[1], outs[-2], outs[-1]], expected, strict=True
    ):
        np.testing.assert_array_equal(actual.numpy(), reference)
    expected_near = nearest(index.data, queries, cap)
    np.testing.assert_array_equal(outs[4].numpy(), np.asarray(expected_near[0]) * 2)
    for actual, reference in zip(outs[5:8], expected_near[1:], strict=True):
        np.testing.assert_array_equal(actual.numpy(), reference)
    for actual, reference in zip(
        outs[2:4], other(index.data, queries, cap)[:2], strict=True
    ):
        np.testing.assert_array_equal(actual.numpy(), reference)


def _three_segment_tree(segments):
    primitive = Segments2()
    starts, ends = np.asarray(segments, dtype=np.float32).transpose(1, 0, 2)
    lo = primitive.space.embed_points_np(np.minimum(starts, ends))
    hi = primitive.space.embed_points_np(np.maximum(starts, ends))
    # Root's left subtree contains segments 0 and 1. Its right child is leaf 2.
    payload = BVHPayload(
        np.stack([lo.min(0), lo[:2].min(0), *lo]),
        np.stack([hi.max(0), hi[:2].max(0), *hi]),
        np.array([1, 2, -1, -1, -1]),
        np.array([4, 3, -1, -1, -1]),
        np.array([0, 0, 0, 1, 2]),
        np.array([0, 0, 1, 1, 1]),
        np.arange(3),
        np.array(0),
    )
    spec = bvh.IndexSpec(primitive)
    data = pack_built_tree(spec, primitive.data(starts, ends), payload, lo, hi)
    return spec, data


@pytest.mark.parametrize(("mode", "kind"), [
    *((mode, kind) for mode in ("first", "any", "count", "all")
      for kind in ("segments2", "triangles")),
    ("first", "slab_order"), ("any", "slab_order"),
    ("count", "slab_cap"), ("all", "slab_cap"),
])
def test_ray_device_modes_match_host(mode, kind):
    cap, stack = 10.0, 64
    two_hits = mode == "all" and kind in ("segments2", "slab_cap")
    if kind == "slab_order":
        spec, payload = _three_segment_tree([
            [(1, -1), (1, 1)], [(3, -1), (3, 1)], [(1, -1), (4, 1)],
        ])
        stack = 1
    elif kind == "slab_cap":
        past_cap = 1 + 17 * 2**-23
        spec, payload = _three_segment_tree([
            [(1, -1), (1, 1)], [(past_cap, -1), (past_cap, 1)], [(1, -1), (1, 1)],
        ])
        cap, stack = 1.0, 1
    elif two_hits:
        segments = Segments2()
        index = bvh.build(segments, segments.data([[1., -1.], [2., -1.]], [[1., 1.], [2., 1.]]))
        spec, payload = index.spec, index.data
    else:
        index, _ = prepare(builtin_geometry(kind, 64))
        spec, payload = index.spec, index.data
    primitive = spec.primitive
    tree, geometry = payload
    query = bind_rays(spec, mode, exclude=True, stack_capacity=stack)
    ray = query.device
    Vec, Geometry = primitive.space.point_type, primitive.data_type
    if mode in ("first", "all"):
        Times = wp.array2d(dtype=float) if mode == "all" else wp.array(dtype=float)
        Faces = wp.array2d(dtype=int) if mode == "all" else wp.array(dtype=int)

        @wp.kernel(module="unique", enable_backward=False)
        def kernel(
            tree: DeviceTree,
            geometry: Geometry,
            origins: wp.array(dtype=Vec),
            directions: wp.array(dtype=Vec),
            times: Times,
            faces: Faces,
            counts: wp.array(dtype=int),
            statuses: wp.array(dtype=int),
        ):
            i = wp.tid()
            wp.static(ray)(
                origins[i],
                directions[i],
                0.0,
                wp.static(cap),
                -1,
                tree,
                geometry,
                times,
                faces,
                counts,
                statuses,
                i,
            )
    else:

        @wp.kernel(module="unique", enable_backward=False)
        def kernel(
            tree: DeviceTree,
            geometry: Geometry,
            origins: wp.array(dtype=Vec),
            directions: wp.array(dtype=Vec),
            counts: wp.array(dtype=int),
            statuses: wp.array(dtype=int),
        ):
            i = wp.tid()
            wp.static(ray)(
                origins[i],
                directions[i],
                0.0,
                wp.static(cap),
                -1,
                tree,
                geometry,
                counts,
                statuses,
                i,
            )

    configure_query_kernel(kernel, query)
    origins = np.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], np.float32
    )
    origins = np.ascontiguousarray(origins[:, :primitive.space.point_shape[0]])
    directions = np.zeros_like(origins)
    directions[:, 0] = 1.0
    directions[:, 1] = -0.0
    device = _device()
    inputs = [
        device_payload(DeviceTree, tree, device),
        device_payload(Geometry, geometry, device),
        wp.array(origins, dtype=Vec, device=device),
        wp.array(directions, dtype=Vec, device=device),
    ]
    outputs = [
        wp.empty(3, dtype=int, device=device),
        wp.empty(3, dtype=int, device=device),
    ]
    capacity = 2 if two_hits else 1
    if mode in ("first", "all"):
        shape = (3, capacity) if mode == "all" else 3
        outputs = [
            wp.empty(shape, dtype=float, device=device),
            wp.empty(shape, dtype=int, device=device),
            *outputs,
        ]
    if mode == "all":
        times, faces, counts, statuses = outputs
        wider_times = wp.empty((3, capacity + 1), dtype=float, device=device)
        with pytest.raises(ValueError, match=r"same \(rows, capacity\) shape"):
            validate_all_hit_outputs(wider_times, faces, counts, statuses, device=device)
        validate_all_hit_outputs(times, faces, counts, statuses, device=device)
        if two_hits:
            same_storage = wp.empty(4, dtype=int, device=device)
            with pytest.raises(ValueError, match=r"counts and statuses output storage must be disjoint"):
                validate_all_hit_outputs(times, faces, counts, counts, device=device)
            with pytest.raises(ValueError, match=r"counts and statuses output storage must be disjoint"):
                validate_all_hit_outputs(times, faces, same_storage[:3], same_storage[1:], device=device)
        if device.is_cuda:
            cpu_statuses = wp.empty(statuses.shape, dtype=int, device="cpu")
            with wp.ScopedDevice(device), pytest.raises(ValueError, match="statuses is on cpu"):
                validate_all_hit_outputs(times, faces, counts, cpu_statuses, device=None)
    wp.launch(kernel, dim=3, inputs=inputs, outputs=outputs, device=device)
    args = {"max_hits": capacity} if mode == "all" else {}
    expected = query(payload, origins, directions, cap, exclude_face=-1, **args)
    for actual, reference in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(actual.numpy(), reference)
    if two_hits:
        assert outputs[-2].numpy()[0] == 2
        assert outputs[-1].numpy()[0] == 1
    if stack == 1:
        control = bind_rays(spec, mode, exclude=True)(
            payload, origins, directions, cap, exclude_face=-1, **args
        )
        for actual, reference in zip(outputs, control, strict=True):
            np.testing.assert_array_equal(actual.numpy(), reference)
        assert outputs[-1].numpy()[0] == 1
        if mode == "first":
            assert outputs[0].numpy()[0] == 1.0
            assert outputs[1].numpy()[0] == 0
        if mode in ("count", "all"):
            assert outputs[-2].numpy()[0] == 2


@pytest.mark.parametrize("kind", ["segments2", "triangles"])
def test_boundary_device_functions_compose(kind):
    index, raw = prepare(builtin_geometry(kind, 64))
    boundary = prepare_boundary(index, raw, {"closest_silhouette"})
    primitive = index.spec.primitive
    tree, geometry = index.data
    classification = bind_classification(index.spec)
    overlap = bind_overlap(index.spec)
    silhouette = bind_silhouette(index.spec)
    star = bind_star_radius(index.spec)
    robin = bind_robin_radius(index.spec)
    sample = bind_boundary_sample(index.spec)
    sample_meta = prepare_boundary_sample(index.spec, boundary)
    robin_meta = prepare_robin(boundary, 0.5)
    cf, ov, sf, st, rb, sp = [
        q.device for q in [classification, overlap, silhouette, star, robin, sample]
    ]
    Vec, Geometry = primitive.space.point_type, primitive.data_type
    Core, Feature, Coeff = robin.group_types
    Sampling = sample.group_types[0]

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        tree: DeviceTree,
        geometry: Geometry,
        core: Core,
        feature: Feature,
        coeff: Coeff,
        sampling: Sampling,
        points: wp.array(dtype=Vec),
        scalar: wp.array2d(dtype=float),
        status: wp.array2d(dtype=int),
        vectors: wp.array2d(dtype=Vec),
    ):
        i = wp.tid()
        point = points[i]
        sign, cs = wp.static(cf)(point, tree, geometry, core)
        hit, os = wp.static(ov)(point - Vec(0.25), point + Vec(0.25), tree, geometry)
        closest, distance, edge, ss = wp.static(sf)(point, 3.0, tree, feature)
        radius, ts = wp.static(st)(point, 3.0, tree, feature)
        rradius, rs = wp.static(rb)(point, 3.0, tree, geometry, core, feature, coeff)
        sampled, normal, pdf, face, ps = wp.static(sp)(
            point, 3.0, wp.vec3(0.1, 0.2, 0.3), tree, geometry, sampling
        )
        scalar[i, 0] = sign
        scalar[i, 1] = distance
        scalar[i, 2] = radius
        scalar[i, 3] = rradius
        scalar[i, 4] = pdf
        status[i, 0] = cs
        status[i, 1] = hit
        status[i, 2] = os
        status[i, 3] = edge
        status[i, 4] = ss
        status[i, 5] = ts
        status[i, 6] = rs
        status[i, 7] = face
        status[i, 8] = ps
        vectors[i, 0] = closest
        vectors[i, 1] = sampled
        vectors[i, 2] = normal

    configure_query_kernel(
        kernel, classification, overlap, silhouette, star, robin, sample
    )
    points = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], np.float32
    )[:, :primitive.space.point_shape[0]]
    device = _device()
    inputs = [
        device_payload(schema, host, device)
        for schema, host in [
            (DeviceTree, tree),
            (Geometry, geometry),
            (Core, boundary.core),
            (Feature, boundary.silhouette),
            (Coeff, robin_meta.coefficients),
            (Sampling, sample_meta),
        ]
    ]
    inputs.append(wp.array(points, dtype=Vec, device=device))
    outputs = [
        wp.empty((3, 5), dtype=float, device=device),
        wp.empty((3, 9), dtype=int, device=device),
        wp.empty((3, 3), dtype=Vec, device=device),
    ]
    wp.launch(kernel, dim=3, inputs=inputs, outputs=outputs, device=device)
    scalars, statuses, vectors = [x.numpy() for x in outputs]
    expected = [
        classification(boundary, points),
        overlap(index.data, points - 0.25, points + 0.25),
        silhouette(boundary, points, 3.0),
        star(boundary, points, 3.0),
        robin(robin_meta, points, 3.0),
        sample(sample_meta, points, 3.0, np.array([0.1, 0.2, 0.3])),
    ]
    refs_scalar = [
        expected[0][0],
        expected[2][1],
        expected[3][0],
        expected[4][0],
        expected[5][2],
    ]
    refs_status = [
        expected[0][1],
        *expected[1],
        expected[2][2],
        expected[2][3],
        expected[3][1],
        expected[4][1],
        expected[5][3],
        expected[5][4],
    ]
    for i, ref in enumerate(refs_scalar):
        np.testing.assert_array_equal(scalars[:, i], ref)
    for i, ref in enumerate(refs_status):
        np.testing.assert_array_equal(statuses[:, i], ref)
    for i, ref in enumerate([expected[2][0], expected[5][0], expected[5][1]]):
        np.testing.assert_array_equal(vectors[:, i], ref)


def test_configuration_requires_explicit_kernel_and_queries():
    with pytest.raises(TypeError, match="Warp kernel"):
        configure_query_kernel(object(), bind_nearest(bvh.IndexSpec(Points3()), Euclidean()))


def test_external_primitive_device_call_uses_public_contract():
    from tests.typing.warp_api.real_extension import (
        ExternalArrays,
        ExternalData,
        ExternalPoints,
        external_evaluate,
        external_bound,
    )
    import jax.numpy as jnp

    primitive = ExternalPoints()
    index = bvh.build(
        primitive,
        ExternalArrays(jnp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], jnp.float32)),
    )
    tree, geometry = index.data
    query = bind_knn(
        index.spec, 2, evaluate=external_evaluate, lower_bound=external_bound
    )
    knn = query.device

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        tree: DeviceTree,
        geometry: ExternalData,
        scores: wp.array2d(dtype=float),
        ids: wp.array2d(dtype=int),
        summary: wp.array(dtype=int),
    ):
        count, status = wp.static(knn)(
            wp.vec3(1.0, 0.0, 0.0), 10.0, tree, geometry, scores, ids, 0
        )
        summary[0] = count
        summary[1] = status

    configure_query_kernel(kernel, query)
    device = _device()
    outputs = [
        wp.empty((1, 2), dtype=float, device=device),
        wp.empty((1, 2), dtype=int, device=device),
        wp.empty(2, dtype=int, device=device),
    ]
    wp.launch(
        kernel,
        dim=1,
        inputs=[
            device_payload(DeviceTree, tree, device),
            device_payload(ExternalData, geometry, device),
        ],
        outputs=outputs,
        device=device,
    )
    np.testing.assert_array_equal(outputs[0].numpy(), [[1.0, 4.0]])
    np.testing.assert_array_equal(outputs[1].numpy(), [[0, 1]])
    np.testing.assert_array_equal(outputs[2].numpy(), [2, 1])
