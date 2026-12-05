"""Filled-disc contracts through public JAX and Warp device queries."""
from sengi.util.precision import CFP32, FP32
from sengi.warp.device import configure_query_kernel
from decimal import Decimal, localcontext
from fractions import Fraction

import jax
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from sengi import bvh
from sengi.bvh.device_tree import DeviceTree
from sengi.metrics.nearest import Angular, PredicateContext, Silhouette
from sengi.primitives import Discs2, Points2, Segments2
from sengi.primitives.discs.types import DiscsData2
from sengi.queries import boundary_sample, classification, knn, nearest, radius, rays, region
from tests.support._warp_device import device_payload, run_kernel


def f32(values):
    return np.asarray(values, np.float32)


def device_inputs(index):
    device = wp.get_device("cuda:0")
    tree, geometry = index.data
    Geometry = index.spec.primitive.data_type
    return device, Geometry, [device_payload(DeviceTree, tree, device),
                              device_payload(Geometry, geometry, device)]


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
@pytest.mark.parametrize("primitive", [Segments2(), Discs2()], ids=["segments", "discs"])
@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_planar_distance_genericity(primitive, builder, arithmetic):
    # Both layouts have two distinct closest points at a distance of one.
    if isinstance(primitive, Discs2):
        source = primitive.data([[3, 0], [-3, 0]], [2, 2])
    else:
        source = primitive.data([[1, -1], [-1, -1]], [[1, 1], [-1, 1]])
    index = bvh.build(primitive, source, builder=builder, config=bvh.Config(leaf_size_threshold=1))
    nearest_query = nearest.bind(index.spec, arithmetic=arithmetic)
    knn_query = knn.bind(index.spec, 3, arithmetic=arithmetic)
    range_query = radius.bind(index.spec, mode="count", arithmetic=arithmetic)
    queries = f32([[0, 0], [0, 0]])
    caps = f32([1, np.nextafter(np.float32(1), np.float32(0))])
    points, distances, ids, status = jax.jit(jax.vmap(lambda p, c: nearest_query(index.data, p, c)))(queries, caps)
    assert ids[0] in (0, 1)
    np.testing.assert_array_equal(status, [1, 0])
    np.testing.assert_array_equal(distances, [1, np.inf])
    np.testing.assert_array_equal(points[0], [1 if ids[0] == 0 else -1, 0])
    scores, neighbors, counts, status = jax.jit(knn_query)(index.data, queries, caps)
    np.testing.assert_array_equal(scores, [[1, 1, np.inf], [np.inf] * 3])
    np.testing.assert_array_equal(np.sort(neighbors[0]), [-1, 0, 1])
    np.testing.assert_array_equal(neighbors[1], -1)
    np.testing.assert_array_equal(counts, [2, 0])
    np.testing.assert_array_equal(status, [1, 0])
    qcount, qstatus = jax.jit(range_query)(index.data, queries, caps)
    np.testing.assert_array_equal(qcount, [2, 0])
    np.testing.assert_array_equal(qstatus, [1, 0])

    device, Geometry, args = device_inputs(index)

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry, score: wp.array2d(dtype=float),
                 ids: wp.array2d(dtype=int), summary: wp.array(dtype=int)):
        point, distance, index, status = wp.static(nearest_query.device)(wp.vec2(0.0), 1.0, tree, geometry)
        knn_count, knn_status = wp.static(knn_query.device)(wp.vec2(0.0), 1.0, tree, geometry, score, ids, 0)
        range_count, range_status = wp.static(range_query.device)(wp.vec2(0.0), 1.0, tree, geometry)
        summary[0] = status
        summary[1] = int(distance == 1.0 and point[0] == wp.where(index == 0, 1.0, -1.0))
        summary[2] = knn_count
        summary[3] = knn_status
        summary[4] = range_count
        summary[5] = range_status

    dscore, dids, summary = run_kernel(evaluate, 1, args,
        [((1, 3), float), ((1, 3), int), (6, int)],
        queries=(nearest_query, knn_query, range_query), device=device)
    np.testing.assert_array_equal(dscore, scores[:1])
    np.testing.assert_array_equal(np.sort(dids), np.sort(neighbors[:1]))
    np.testing.assert_array_equal(summary, [1, 1, 2, 1, 2, 1])


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
@pytest.mark.parametrize("primitive", [Segments2(), Discs2()], ids=["segments", "discs"])
@pytest.mark.parametrize("builder", ["sah", "lbvh"])
def test_planar_ray_and_region_genericity(primitive, builder, arithmetic):
    if isinstance(primitive, Discs2):
        source = primitive.data([[4, 0], [1, 0]], [1, 1])
    else:
        source = primitive.data([[3, -1], [0, -1]], [[3, 1], [0, 1]])
    index = bvh.build(primitive, source, builder=builder, config=bvh.Config(leaf_size_threshold=1))
    first, any_hit, count, all_hits = (rays.bind(index.spec, mode, arithmetic=arithmetic) for mode in ("first", "any", "count", "all"))
    region_query = region.bind(index.spec, mode="count", policy=primitive.region.specialize(arithmetic), arithmetic=arithmetic)
    orig, direction = f32([-1, 0]), f32([1, 0])
    lower, upper = f32([-1, 0]), f32([0, 0])
    t, face, hit, status = jax.jit(first)(index.data, orig, direction, 4.)
    np.testing.assert_array_equal([t, face, hit, status], [1, 1, 1, 1])
    np.testing.assert_array_equal(jax.jit(any_hit)(index.data, orig, direction, 4.), [1, 1])
    np.testing.assert_array_equal(jax.jit(count)(index.data, orig, direction, 4.), [2, 1])
    np.testing.assert_array_equal(jax.jit(region_query)(index.data, lower, upper), [1, 1])
    times, faces, n, status = all_hits(index.data, orig, direction, 4., max_hits=3)
    np.testing.assert_array_equal(np.sort(times), [1, 4, np.inf])
    np.testing.assert_array_equal(faces[np.argsort(times)], [1, 0, -1])
    np.testing.assert_array_equal([n, status], [2, 1])
    _, _, n, status = all_hits(index.data, orig, direction, 4., max_hits=1)
    np.testing.assert_array_equal([n, status], [2, -2])

    device, Geometry, args = device_inputs(index)

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(tree: DeviceTree, geometry: Geometry, times: wp.array2d(dtype=float),
                 faces: wp.array2d(dtype=int), n: wp.array(dtype=int), status: wp.array(dtype=int),
                 best: wp.array(dtype=float), best_id: wp.array(dtype=int), summary: wp.array(dtype=int)):
        o, d = wp.vec2(-1.0, 0.0), wp.vec2(1.0, 0.0)
        wp.static(first.device)(o, d, 0.0, 4.0, -1, tree, geometry, best, best_id, n, status, 0)
        summary[0] = n[0]
        summary[1] = status[0]
        wp.static(any_hit.device)(o, d, 0.0, 4.0, -1, tree, geometry, n, status, 0)
        summary[2] = n[0]
        summary[3] = status[0]
        wp.static(count.device)(o, d, 0.0, 4.0, -1, tree, geometry, n, status, 0)
        summary[4] = n[0]
        summary[5] = status[0]
        wp.static(all_hits.device)(o, d, 0.0, 4.0, -1, tree, geometry, times, faces, n, status, 0)
        r, s = wp.static(region_query.device)(o, wp.vec2(0.0), tree, geometry)
        summary[6] = r
        summary[7] = s

    dt, did, dn, ds, bt, bi, summary = run_kernel(evaluate, 1, args,
        [((1, 3), float), ((1, 3), int), (1, int), (1, int), (1, float), (1, int), (8, int)],
        queries=(first, any_hit, count, all_hits, region_query), device=device)
    np.testing.assert_array_equal(np.sort(dt[0]), [1, 4, np.inf])
    np.testing.assert_array_equal(did[0, np.argsort(dt[0])], [1, 0, -1])
    np.testing.assert_array_equal([dn[0], ds[0], bt[0], bi[0]], [2, 1, 1, 1])
    np.testing.assert_array_equal(summary, [1, 1, 1, 1, 2, 1, 1, 1])


def test_disc_ray_intervals_overlap_tangency_and_points():
    primitive = Discs2()
    index = bvh.build(primitive, primitive.data([[0, 0], [0, 0], [0, 1]], [1, .5, 0]),
                      config=bvh.Config(leaf_size_threshold=1))
    first = rays.bind(index.spec)
    count = rays.bind(index.spec, "count")
    all_hits = rays.bind(index.spec, "all")
    above = np.nextafter(np.float32(1), np.float32(np.inf))
    low = f32([0, 0, 0, 0, 1, 1, 0.5, 0.25, 0, 0, -2, 0])
    high = f32([3, 1, 3, 3, 1, 1, 0.5, 0.25, 2, 2, -1, 1])
    o = f32([[-2, 0], [-2, 0], [-2, 1], [-2, above], [-2, 0], [-2, 1],
             [0, 0], [-2, 0], [0, 0], [-2, 0], [0, 0], [-2, 1]])
    d = np.broadcast_to(f32([1, 0]), o.shape)
    expected = [{0: 1, 1: 1.5}, {0: 1}, {0: 2, 2: 2}, {}, {0: 1}, {},
                {0: .5, 1: .5}, {}, {0: 0, 1: 0}, {0: 1, 1: 1.5}, {0: -1}, {}]
    times, ids, counts, status = all_hits(index.data, o, d, high, min_t=low, max_hits=3)
    np.testing.assert_array_equal(counts, [len(row) for row in expected])
    np.testing.assert_array_equal(status, np.asarray(counts) > 0)
    for got_ids, got_times, want in zip(np.asarray(ids), np.asarray(times), expected):
        assert dict(zip(got_ids[got_ids >= 0], got_times[got_ids >= 0])) == want
        assert np.all(np.isposinf(got_times[got_ids < 0]))
    np.testing.assert_array_equal(count(index.data, o, d, high, min_t=low)[0], counts)
    t, face, _, status = first(index.data, o, d, high, min_t=np.maximum(low, 0))
    for i, row in enumerate(expected):
        if high[i] < 0:
            assert status[i] == -1
        elif row:
            assert status[i] == 1
            assert t[i] == min(row.values()) == row[int(face[i])]
        else:
            assert status[i] == 0


def test_disc_ray_time_overflow_matches_segments():
    disc, segment = Discs2(), Segments2()
    x = 2.0 ** 120
    discs = bvh.build(disc, disc.data([[x, 0]], [0]))
    segments = bvh.build(segment, segment.data([[x, -1]], [[x, 1]]))
    max_time = np.finfo(np.float32).max
    # The final origin gives an exact event time of FLT_MAX at direction 2^-7.
    origin = f32([[0, 0], [0, 0], [0, 0], [-x + 2.0 ** 97, 0]])
    direction = f32([[2.0 ** -32, 0], [2.0 ** -32, 0], [2.0 ** -7, 0], [2.0 ** -7, 0]])
    caps = f32([np.inf, max_time, np.inf, max_time])
    for mode in ("first", "all", "any", "count"):
        kwargs = {"max_hits": 1} if mode == "all" else {}
        actual = rays.bind(discs.spec, mode)(discs.data, origin, direction, caps, **kwargs)
        expected = rays.bind(segments.spec, mode)(segments.data, origin, direction, caps, **kwargs)
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(actual[-1], [-1 if mode in ("first", "all") else 1, 0, 1, 1])
        if mode == "first":
            assert actual[0][-1] == max_time
        if mode == "all":
            assert actual[0][-1, 0] == max_time


@pytest.mark.parametrize("center, origin_x, radius, sign, separation", [
    (2**119, -(2**119 - 2**95), 1, 1, -256),
    (2**119, -(2**119 - 2**95), 0, 1, 0),
    (2**120, -0.5, 2**95, 1, 128),
    (0.5, 2**119, 2**119 - 2**95, -1, -128),
    (0, 2**119, 2**119 - 2**95, -1, 0),
    (-2**119, 2**119 - 2**95, 1, -1, 256),
])
def test_disc_ray_overflow_uncertainty_at_float32_midpoint(center, origin_x, radius, sign, separation):
    primitive = Discs2()
    centers, radii = f32([[center, 0]]), f32([radius])
    origin, direction = f32([origin_x, 0]), f32([2.0 ** -8, 0])
    entry = (frac(centers[0, 0]) - frac(radii[0]) - frac(origin[0])) / frac(direction[0])
    assert sign * entry == 2**128 - 2**103 + separation
    index = bvh.build(primitive, primitive.data(centers, radii))
    interval = {"min_t": 0.0 if sign > 0 else -np.inf}
    maximum = np.inf if sign > 0 else 0.0
    count, status = rays.bind(index.spec, "count")(index.data, origin, direction, maximum, **interval)
    np.testing.assert_array_equal([count, status], [1, 1])

    # First accepts forward intervals. All also accepts negative times.
    timed_modes = ("first", "all") if sign > 0 else ("all",)
    for mode in timed_modes:
        kwargs = {"max_hits": 1} if mode == "all" else {}
        times, ids, hits, status = rays.bind(index.spec, mode)(
            index.data, origin, direction, maximum, **interval, **kwargs)
        # These exact times differ by at most 256 at scale 2^128.
        # Either rounding at the binary32 overflow boundary is within
        # the policy's scale-relative uncertainty here.
        assert int(status) in (-1, 1)
        if int(status) == 1:
            np.testing.assert_array_equal(times, sign * np.finfo(np.float32).max)
            np.testing.assert_array_equal(ids, 0)
            np.testing.assert_array_equal(hits, 1)


def test_disc_projection_and_extreme_bounds():
    primitive = Discs2()
    tiny = np.nextafter(np.float32(0), np.float32(1))
    half_max = np.finfo(np.float32).max / np.float32(2)
    centers = f32([[0, 0], [1, -1], [2.0 ** 80, 0], [tiny, -tiny],
                   [half_max, -half_max], [0, 1.0 - 2.0 ** -24]])
    radii = f32([5, tiny, 2.0 ** 79, 2.0 * tiny, half_max, 2.0 ** -25])
    source = primitive.data(centers, radii)
    lower, upper = primitive.bounds(source)
    for c, r, lo, hi in zip(centers, radii, lower, upper):
        for x, l, u in zip(c, lo, hi):
            assert frac(l) <= frac(x) - frac(r) <= frac(x) + frac(r) <= frac(u)

    device = wp.get_device("cuda:0")

    @wp.kernel(module="unique", enable_backward=False)
    def item_bounds(data: DiscsData2, low: wp.array(dtype=wp.vec3), high: wp.array(dtype=wp.vec3)):
        row = wp.tid()
        lo, hi = wp.static(primitive.bounds_of_item)(wp.static(primitive.load)(data, row))
        low[row] = lo
        high[row] = hi

    configure_query_kernel(item_bounds, nearest.bind(bvh.IndexSpec(primitive)))
    dlo, dhi = (wp.empty(len(centers), dtype=wp.vec3, device=device) for _ in range(2))
    wp.launch(item_bounds, len(centers), inputs=[device_payload(DiscsData2, source, device)],
              outputs=[dlo, dhi], device=device)
    np.testing.assert_array_equal(dlo.numpy(), np.pad(lower, ((0, 0), (0, 1))))
    np.testing.assert_array_equal(dhi.numpy(), np.pad(upper, ((0, 0), (0, 1))))

    index = bvh.build(primitive, primitive.data([[0, 0]], [5]))
    q = f32([[0, 0], [1, 2], [6, 8], [5, 0]])
    expected = f32([[0, 0], [1, 2], [3, 4], [5, 0]])
    p, d, i, s = nearest.bind(index.spec)(index.data, q, f32([0, 0, 5, 0]))
    np.testing.assert_array_equal(p, expected)
    np.testing.assert_array_equal(d, [0, 0, 5, 0])
    np.testing.assert_array_equal(i, 0)
    np.testing.assert_array_equal(s, 1)
    d, p, n, s = knn.bind(index.spec, 1, return_points=True)(index.data, q, f32([0, 0, 5, 0]))
    np.testing.assert_array_equal(p[:, 0], expected)
    np.testing.assert_array_equal(d[:, 0], [0, 0, 5, 0])
    np.testing.assert_array_equal(n, 1)
    np.testing.assert_array_equal(s, 1)
    index = bvh.build(primitive, primitive.data([[1, 0]], [1]))
    p, _, _, _ = nearest.bind(index.spec)(index.data, f32([[-tiny, 0], [tiny, 0]]))
    np.testing.assert_allclose(p, [[0, 0], [tiny, 0]], rtol=0., atol=tiny)
    index = bvh.build(primitive, primitive.data([[2, 3]], [0]))
    p, d, _, s = nearest.bind(index.spec)(index.data, f32([2, 3]), 0.)
    np.testing.assert_array_equal(p, [2, 3])
    np.testing.assert_array_equal([d, s], [0, 1])


def frac(value):
    return Fraction(float(value))


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_disc_cancellation_at_closed_cap_and_ray_order(arithmetic):
    primitive = Discs2()
    origin = f32([-3 / 32, 0])
    direction = f32([1, 0])
    centers = f32([[2.0 ** 17, 0], [1 / 32, 0]])
    radii = f32([2.0 ** 17, 1 / 64])
    entries = [frac(c[0]) - frac(r) - frac(origin[0]) for c, r in zip(centers, radii)]
    cap = float(min(entries))
    index = bvh.build(primitive, primitive.data(centers, radii))

    point, distance, identifier, status = nearest.bind(index.spec, arithmetic=arithmetic)(index.data, origin, cap)
    np.testing.assert_array_equal(point, [0, 0])
    np.testing.assert_array_equal([distance, identifier, status], [cap, 0, 1])
    distances, ids, count, status = knn.bind(index.spec, 2, arithmetic=arithmetic)(index.data, origin, cap)
    np.testing.assert_array_equal(distances, [cap, np.inf])
    np.testing.assert_array_equal(ids, [0, -1])
    np.testing.assert_array_equal([count, status], [1, 1])
    count, status = radius.bind(index.spec, mode="count", arithmetic=arithmetic)(index.data, origin, cap)
    np.testing.assert_array_equal([count, status], [1, 1])

    times, ids, count, status = rays.bind(index.spec, "all", arithmetic=arithmetic)(
        index.data, origin, direction, 1.0, max_hits=2)
    assert sorted(ids.tolist()) == [0, 1]
    uncertainty = ((2.0 ** -24 if arithmetic is FP32 else 2.0 ** -48) * 2.0 ** 17)
    np.testing.assert_allclose(np.asarray(times)[np.argsort(ids)], list(map(float, entries)),
                               atol=4*uncertainty, rtol=2.0**-22)
    np.testing.assert_array_equal([count, status], [2, 1])


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
@pytest.mark.parametrize("exponent, axes, signs", [
    (8, [0, 1], [1, 1]), (12, [1, 0], [1, -1]), (15, [0, 1], [-1, -1]),
])
def test_disc_oblique_containment_at_zero_cap(arithmetic, exponent, axes, signs):
    primitive = Discs2()
    r = 2.0 ** exponent
    center = f32([3 * r, 4 * r])[axes] * f32(signs)
    queries = f32([[-27 / 32, 11 / 16], [11 / 16, -15 / 32], [0, 0], [-3 / 32, -4 / 32]])
    queries = queries[:, axes] * f32(signs)
    gaps = [sum((frac(x) - frac(c)) ** 2 for x, c in zip(q, center)) - frac(5 * r) ** 2
            for q in queries]
    index = bvh.build(primitive, primitive.data(center[None, :], [5 * r]))
    count, status = region.bind(index.spec, mode="count", arithmetic=arithmetic)(index.data, queries, queries)
    np.testing.assert_array_equal(status, 1)
    scale = 2*(5*r)**2
    unit = 2.0**-24
    bound = (8*unit if arithmetic is FP32 else 24*unit**2)*scale
    stable = np.abs(np.asarray(gaps, dtype=float)) > bound
    np.testing.assert_array_equal(np.asarray(count)[stable], (np.asarray(gaps) <= 0)[stable])

    points, distances, _, status = nearest.bind(index.spec, arithmetic=arithmetic)(index.data, queries, 0.)
    inside = (np.asarray(gaps) < 0) & stable
    np.testing.assert_array_equal(np.asarray(points)[inside], queries[inside])
    np.testing.assert_array_equal(np.asarray(distances)[inside], 0.)
    np.testing.assert_array_equal(np.asarray(status)[inside], 1)


def test_disc_axial_projection_at_exact_closed_cap():
    primitive = Discs2()
    index = bvh.build(primitive, primitive.data([[0, 0]], [1]))
    directions = f32([[1, 0], [-1, 0], [0, 1], [0, -1]])
    queries = (41 / 32) * directions
    cap = 9 / 32
    points, distances, _, status = nearest.bind(index.spec)(index.data, queries, cap)
    np.testing.assert_array_equal(points, directions)
    np.testing.assert_array_equal(distances, cap)
    np.testing.assert_array_equal(status, 1)
    distances, _, count, status = knn.bind(index.spec, 1)(index.data, queries, cap)
    np.testing.assert_array_equal(distances, cap)
    np.testing.assert_array_equal(count, 1)
    np.testing.assert_array_equal(status, 1)
    count, status = radius.bind(index.spec, mode="count")(index.data, queries, cap)
    np.testing.assert_array_equal(count, 1)
    np.testing.assert_array_equal(status, 1)


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_disc_oblique_projection_has_bounded_cancellation(arithmetic):
    primitive = Discs2()
    r = 2.0 ** 11
    index = bvh.build(primitive, primitive.data([[3 * r, 4 * r]], [5 * r]))
    point, distance, _, status = nearest.bind(index.spec, arithmetic=arithmetic)(index.data, f32([-3 / 32, -4 / 32]))
    unit = 2.0 ** -24
    tolerance = 32 * (unit if arithmetic is FP32 else unit**2) * 5*r
    np.testing.assert_allclose(point, [0, 0], atol=tolerance)
    np.testing.assert_allclose(distance, 5 / 32, atol=2*tolerance, rtol=2.0 ** -22)
    assert status == 1


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_disc_projection_at_axial_extrema(axis, sign):
    primitive = Discs2()
    for exponent in [-40, -22, 0, 30, 50, 60]:
        center = np.zeros((1, 2), dtype=np.float32)
        center[0, axis] = sign * 2.0 ** exponent
        index = bvh.build(primitive, primitive.data(center, [2.0 ** exponent]))
        query = np.zeros((2, 2), dtype=np.float32)
        query[:, axis] = -sign * f32([2.0 ** (exponent - 6), 2.0 ** (exponent - 55)])
        point, _, ids, status = nearest.bind(index.spec)(index.data, query)
        np.testing.assert_array_equal(point, 0)
        np.testing.assert_array_equal(ids, 0)
        np.testing.assert_array_equal(status, 1)


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_disc_projection_against_high_precision_oracle(arithmetic):
    primitive = Discs2()
    rng = np.random.default_rng(21)
    offsets = f32(rng.uniform(-3, 3, (96, 2)))
    offsets[:5] = [[-1 / 64, 2.0 ** -e] for e in (4, 12, 18, 24, 35)]
    tiny = np.nextafter(np.float32(0), np.float32(1))
    for exponent in (-40, 0, 50):
        r = 2.0 ** exponent
        index = bvh.build(primitive, primitive.data([[r, 0]], [r]))
        queries = offsets * np.float32(r)
        points, _, ids, status = nearest.bind(index.spec, arithmetic=arithmetic)(index.data, queries)
        expected = []
        with localcontext() as ctx:
            ctx.prec = 110
            radius = Decimal(r)
            for x, y in queries:
                x, y = Decimal(float(x)), Decimal(float(y))
                dx = x - radius
                norm = (dx * dx + y * y).sqrt()
                if norm <= radius:
                    expected.append((float(x), float(y)))
                else:
                    scale = radius / norm
                    expected.append((float(radius + dx * scale), float(y * scale)))
        unit = 2.0**-24
        error = 32 * (unit if arithmetic is FP32 else unit**2) * 4*r
        np.testing.assert_allclose(points, f32(expected), rtol=2.0 ** -22, atol=error + tiny)
        np.testing.assert_array_equal(ids, 0)
        np.testing.assert_array_equal(status, 1)


def test_point_disc_overflow_matches_points():
    disc, point = Discs2(), Points2()
    discs = bvh.build(disc, disc.data([[0, 0]], [0]))
    points = bvh.build(point, point.data([[0, 0]]))
    query = np.broadcast_to(f32([2.0 ** 70, 0]), (3, 2))
    caps = f32([2.0 ** 67, np.inf, .5])
    for bind in (nearest.bind, lambda spec: knn.bind(spec, 1),
                 lambda spec: radius.bind(spec, mode="count")):
        actual = bind(discs.spec)(discs.data, query, caps)
        expected = bind(points.spec)(points.data, query, caps)
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(actual[-1], [-1, -1, 0])


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_disc_region_against_dyadic_oracle(arithmetic):
    primitive = Discs2()
    rng = np.random.default_rng(204)
    tiny = np.nextafter(np.float32(0), np.float32(1))
    centers = f32([[0, 0], [1, 0], [2.0 ** 90, -2.0 ** 120], [0, 0]])
    radii = f32([5, 1, 2.0 ** 67, tiny])
    q = f32([[3, 4], [3, np.nextafter(np.float32(4), np.float32(np.inf))], [5, 0], [5, tiny],
             [-tiny, 0], [0, 0], [tiny, 0], [tiny, tiny], [2.0 ** 90, -2.0 ** 120]])
    q = np.concatenate([q, f32(rng.uniform(-8, 8, (64, 2)))])
    lo = np.concatenate([q, f32(rng.uniform(-8, 8, (65, 2)))])
    hi = np.concatenate([q, lo[len(q):] + f32(rng.uniform(0, 3, (65, 2)))])
    minimum, maximum = [], []
    unit = Fraction(1, 2**24)
    factor = 12*unit if arithmetic is FP32 else 32*unit*unit
    for lower, upper in zip(lo, hi):
        definite = possible = 0
        for center, r in zip(centers, radii):
            distance = sum((frac(clamped) - frac(value)) ** 2
                           for clamped, value in zip(np.clip(center, lower, upper), center))
            radius2 = frac(r) ** 2
            gap, error = distance - radius2, factor * (distance + radius2) + Fraction(1, 2**250)
            definite += gap < -error
            possible += gap <= error
        minimum.append(definite)
        maximum.append(possible)
    index = bvh.build(primitive, primitive.data(centers, radii), config=bvh.Config(leaf_size_threshold=1))
    n, s = jax.jit(region.bind(index.spec, mode="count", arithmetic=arithmetic))(index.data, lo, hi)
    assert np.all(np.asarray(n) >= minimum)
    assert np.all(np.asarray(n) <= maximum)
    np.testing.assert_array_equal(s, 1)


@pytest.mark.parametrize("arithmetic", [FP32, CFP32], ids=lambda mode: mode.name)
def test_disc_ray_against_high_precision_roots(arithmetic):
    primitive = Discs2()
    rng = np.random.default_rng(55)
    tiny = np.nextafter(np.float32(0), np.float32(1))
    index = bvh.build(primitive, primitive.data([[0, tiny]], [1]))
    origin = f32(rng.uniform(-4, 4, (160, 2)))
    direction = f32(rng.uniform(-2, 2, origin.shape))
    start = f32(rng.uniform(-2, 0, len(origin)))
    end = f32(rng.uniform(0, 5, len(origin)))
    # The first two rays differ from exact tangency by one subnormal. The
    # others force the division-based slab path or hit after a large offset.
    origin[:7] = [[-2, 1], [-2, -1], [-2, 0], [0, 0], [-1, 0], [-2.0 ** 90, 0], [-2, 0]]
    direction[:7] = [[1, 0], [1, 0], [1, tiny], [tiny, 1], [0, 1], [2.0 ** 90, 0], [2.0 ** -100, 0]]
    start[:7] = 0
    end[:7] = [4, 4, 4, 0, 1, 1, 2.0 ** 102]
    ns, hits = [], []
    with localcontext() as ctx:
        ctx.prec = 250
        for (ox, oy), (dx, dy), lo, hi in zip(origin, direction, start, end):
            ox, oy, dx, dy, lo, hi = map(lambda v: Decimal(float(v)), (ox, oy, dx, dy, lo, hi))
            oy -= Decimal(float(tiny))
            a, b, c = dx * dx + dy * dy, ox * dx + oy * dy, ox * ox + oy * oy - 1
            disc = b * b - a * c
            hit = False
            if disc >= 0:
                root = disc.sqrt()
                enter, leave = max(lo, (-b - root) / a), min(hi, (-b + root) / a)
                hit = enter <= leave
            ns.append(int(hit))
            hits.append(float(enter) if hit else np.inf)
    times, ids, n, s = rays.bind(index.spec, "all", arithmetic=arithmetic)(
        index.data, origin, direction, end, min_t=start, max_hits=1)
    # The first seven rows probe subnormal factors and unstable tangencies.
    # The ordinary rows are well separated and have stable exact answers.
    stable = slice(7, None)
    np.testing.assert_array_equal(n[stable], ns[stable])
    np.testing.assert_array_equal(s[stable], ns[stable])
    np.testing.assert_array_equal(ids[stable, 0], np.asarray(ns[stable]) - 1)
    np.testing.assert_allclose(times[stable, 0], f32(hits[stable]), rtol=2.0 ** -18, atol=2.0**-22)


def test_arithmetic_selection_changes_a_resolved_disc_sign():
    primitive = Discs2()
    index = bvh.build(primitive, primitive.data([[0, 0]], [1]))
    point = f32([1, 2.0**-13])
    # The positive gap is between the pair and plain float error bounds.
    gap = frac(point[0])**2 + frac(point[1])**2 - 1
    assert 32*Fraction(1, 2**48) < gap < Fraction(1, 2**24)
    plain = region.bind(index.spec)
    pair = region.bind(index.spec, arithmetic=CFP32)
    assert plain is region.bind(index.spec, arithmetic=FP32)
    assert plain is not pair
    assert plain.describe()["components"]["arithmetic"] == "fp32"
    assert pair.describe()["components"]["arithmetic"] == "cfp32"
    np.testing.assert_array_equal(jax.jit(plain)(index.data, point, point), [1, 1])
    np.testing.assert_array_equal(jax.jit(pair)(index.data, point, point), [0, 1])
    with pytest.raises(TypeError, match="arithmetic"):
        region.bind(index.spec, arithmetic="cfp32")


def test_disc_data_validation_and_missing_capabilities():
    primitive = Discs2()
    invalid = [
        ([[0, 1, 2]], [1]), ([[0, 1]], [[1]]), ([[0, 1]], []),
        ([[0, 1]], [-1]), ([[0, 1]], [np.inf]), ([[np.nan, 1]], [1]),
        ([[np.finfo(np.float32).max, 0]], [1]),
    ]
    for centers, radii in invalid:
        with pytest.raises(ValueError):
            primitive.data(centers, radii)
    index = bvh.build(primitive, primitive.data(np.empty((0, 2), np.float32), []))
    p, d, i, s = nearest.bind(index.spec)(index.data, f32([0, 0]))
    np.testing.assert_array_equal(p, 0)
    np.testing.assert_array_equal([d, i, s], [np.inf, -1, 0])
    with pytest.raises(TypeError, match="EndpointOps"):
        Angular().bind(primitive, FP32)
    with pytest.raises(TypeError, match="AdjacentNormalOps"):
        Silhouette().bind(primitive, PredicateContext(wp.vec2), FP32)
    with pytest.raises(TypeError, match="ClassificationOps"):
        classification.bind(index.spec)
    with pytest.raises(TypeError, match="MeasureOps"):
        boundary_sample.bind(index.spec)
