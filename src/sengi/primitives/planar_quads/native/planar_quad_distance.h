#pragma once
#include "planar_quad.h"
#include "../../../geometry/native/box_distance.h"
#include "../../../geometry/native/segment_distance.h"

namespace bvh {

// Each component of the cross of two coordinate differences expands into
// eight signed products of binary32 coordinates, each exact in binary64.
CUDA_CALLABLE inline double cross_component_term(const CoordinateDifference &a,
                                                  const CoordinateDifference &b,
                                                  int j, int k, int term) {
    if (term & 4) {
        const int swap = j;
        j = k;
        k = swap;
    }
    const double x = term & 1 ? -double(a.start[j]) : double(a.end[j]);
    const double y = term & 2 ? -double(b.start[k]) : double(b.end[k]);
    return term & 4 ? -x * y : x * y;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
int exact_planar_quad_side(const CoordinateDifference &edge, const CoordinateDifference &view,
                           const CoordinateDifference &ab, const CoordinateDifference &bc) {
    DeterminantAccumulator<false> exact;
    #pragma unroll 1
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        #pragma unroll 1
        for (int normal_term = 0; normal_term < 8; ++normal_term) {
            const double n = cross_component_term(ab, bc, j, k, normal_term);
            if (n == 0.0)
                continue;
            #pragma unroll 1
            for (int side_term = 0; side_term < 8; ++side_term) {
                const double s = cross_component_term(edge, view, j, k, side_term);
                exact.add_product(n, s);
            }
        }
    }
    return exact.sign();
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec3d refine_planar_quad_projection(const wp::vec3 &p, const PlanarQuad &face) {
    const wp::vec3d q(p), a(face.a), b(face.b), c(face.c), d(face.d);
    const auto normal = planar_quad_normal<true>(face);
    const auto ab = face.edge(0), bc = face.edge(1);
    const auto abs_n = wp::abs(normal.value);
    auto n = normal.value;
    const double scale = wp::max(wp::abs(n[0]), wp::max(wp::abs(n[1]), wp::abs(n[2])));
    n = n / scale;
    const auto height = wide_det3<true>(ab, bc, {p, face.a});
    const wp::vec3d point = q - n * (height.value / (scale * wp::dot(n, n)));
    const auto inside_edge = [&](const CoordinateDifference &edge) {
        const CoordinateDifference view{p, edge.start};
        const auto u = edge.value<double>(), v = view.value<double>();
        const wp::vec3d forward(u[1] * v[2], u[2] * v[0], u[0] * v[1]);
        const wp::vec3d reverse(u[2] * v[1], u[0] * v[2], u[1] * v[0]);
        const auto cross = forward - reverse;
        // Subtracting a multiple of the normal from p preserves the side.
        // Bound the cross and dot rounding by the componentwise permanent
        // and propagate each component's error in the exact face normal.
        const double side = wp::dot(cross, normal.value);
        const double error = 0x1p-46 * wp::dot(wp::abs(forward) + wp::abs(reverse),
                                               abs_n + normal.error) +
                             wp::dot(wp::abs(cross), normal.error);
        if (wp::abs(side) > error || error == 0.0)
            return side >= 0.0;
        return exact_planar_quad_side(edge, view, ab, bc) >= 0;
    };
    bool inside = true;
    #pragma unroll
    for (int i = 0; i < 4 && inside; ++i)
        inside = inside_edge(face.edge(i));
    if (inside)
        return point;

    const wp::vec3d corners[] = {a, b, c, d};
    auto best = closest_segment(q, a, b);
    const auto choose = [&](const wp::vec3d &candidate) {
        if (wp::dot(candidate - best, (candidate - q) + (best - q)) < 0.0)
            best = candidate;
    };
    #pragma unroll
    for (int i = 1; i < 4; ++i)
        choose(closest_segment(q, corners[i], corners[(i + 1) % 4]));
    return best;
}

CUDA_CALLABLE inline float max_component(const wp::vec3 &v) {
    const wp::vec3 m = wp::abs(v);
    return wp::max(m[0], wp::max(m[1], m[2]));
}

CUDA_CALLABLE inline wp::vec3 project_planar_quad(const wp::vec3 &p, const PlanarQuad &face) {
    const wp::vec3 ac = face.c - face.a, bd = face.d - face.b, view = p - face.a;
    const wp::vec3 forward(ac[1] * bd[2], ac[2] * bd[0], ac[0] * bd[1]);
    const wp::vec3 reverse(ac[2] * bd[1], ac[0] * bd[2], ac[1] * bd[0]);
    const auto n = forward - reverse;
    const float size = wp::max(max_component(view), wp::max(max_component(ac), max_component(bd)));
    // The diagonal cross is the sum of the two oriented triangle normals.
    // Use its actual product magnitudes to bound cancellation componentwise.
    const float normal_scale = max_component(n);
    const float permanent = max_component(wp::abs(forward) + wp::abs(reverse));
    if (size < 0x1p18f && normal_scale > 0x1p-30f && wp::isfinite(normal_scale) &&
        permanent <= 4.f * normal_scale) {
        bool inside = true;
        for (int i = 0; i < 4; ++i) {
            const auto endpoints = face.edge(i);
            const auto edge = endpoints.value<float>();
            const auto offset = p - endpoints.start;
            const float side = wp::dot(wp::cross(edge, offset), n);
            const float width = max_component(edge);
            const float error = 0x1p-16f * normal_scale * width * max_component(offset)
                                + 0x1p-120f * (1.f + normal_scale);
            const bool outside = side < -error;
            inside &= side > error;
            if (outside) {
                const auto from_end = endpoints.end - p;
                const float start = wp::dot(offset, edge), end = wp::dot(from_end, edge);
                const float dot_error = 0x1p-20f * width *
                                        wp::max(max_component(offset), max_component(from_end)) + 0x1p-120f;
                if (start > dot_error && end > dot_error)
                    return closest_segment(p, endpoints.start, endpoints.end);
                const auto right = face.edge((i + 1) % 4).value<float>();
                const float right_error = 0x1p-20f * max_component(right) *
                                          max_component(from_end) + 0x1p-120f;
                if (end < -dot_error && wp::dot(right, from_end) > right_error)
                    return endpoints.end;
                const auto left = face.edge((i + 3) % 4).value<float>();
                const float left_error = 0x1p-20f * max_component(left) *
                                         max_component(offset) + 0x1p-120f;
                if (start < -dot_error && wp::dot(left, offset) > left_error)
                    return endpoints.start;
            }
        }
        if (inside) {
            const float height = wp::dot(view, n);
            if (wp::abs(height) > 0x1p-17f * size * normal_scale)
                return p - n * (height / wp::dot(n, n));
        }
    }
    return wp::vec3(refine_planar_quad_projection(p, face));
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
float planar_quad_wide_score(const wp::vec3 &p, const wp::vec3 &point) {
    const auto delta = wp::vec3d(p) - wp::vec3d(point);
    const double score = wp::dot(delta, delta);
    constexpr double overflow = 0x1.ffffffp127;
    if (wp::abs(score - overflow) <= 0x1p-48 * score) {
        DeterminantAccumulator<true> exact;
        exact.add(-overflow);
        for (int i = 0; i < 3; ++i) {
            exact.add(double(p[i]) * p[i]);
            exact.add(double(point[i]) * point[i]);
            exact.add(-2.0 * double(p[i]) * point[i]);
        }
        return exact.sign() >= 0 ? INFINITY : 3.4028234663852886e38f;
    }
    return float(score);
}

CUDA_CALLABLE inline wp::vec4 planar_quad_candidate(const wp::vec3 &p, const PlanarQuad &face,
                                                     float limit) {
    const wp::vec3 lower = wp::min(wp::min(face.a, face.b), wp::min(face.c, face.d));
    const wp::vec3 upper = wp::max(wp::max(face.a, face.b), wp::max(face.c, face.d));
    if (conservative_box_score(p, lower, upper) > limit)
        return wp::vec4(0.f, 0.f, 0.f, -1.f);
    const wp::vec3 point = wp::min(wp::max(project_planar_quad(p, face), lower), upper);
    const wp::vec3 delta = p - point;
    const float xy = fmaf(delta[0], delta[0], delta[1] * delta[1]);
    const float fast = fmaf(delta[2], delta[2], xy);
    const float score = fast < 0x1p127f ? fast : planar_quad_wide_score(p, point);
    return wp::vec4(point[0], point[1], point[2], score);
}

} // namespace bvh
