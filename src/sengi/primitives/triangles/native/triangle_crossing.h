#pragma once
#include "../../../geometry/native/filtered_determinant.h"

namespace bvh {

// The two determinants use the original binary32 vertices and ray. The
// scaled permanent bounds the FP64 filter, and cancellation goes to the
// exact dyadic accumulator. The quotient enclosure in rounded_plane_parameter
// then certifies binary32 rounding, including at the overflow midpoint.
template <bool StoreTimes>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 refine_triangle_time(wp::vec3 origin, wp::vec3 ray_direction,
                              wp::vec3 a, wp::vec3 b, wp::vec3 c, float lo, float hi) {
    const CoordinateDifference ab{b, a}, ac{c, a};
    const CoordinateDifference offset{a, origin}, direction{ray_direction, {}};
    const auto velocity = wide_det3<false>(ab, ac, direction);
    if (velocity.value == 0.0)
        return wp::vec2(0.f);
    const auto plane = wide_det3<false>(ab, ac, offset);
    const auto compare = [&](double limit) {
        return plane_parameter_side(ab, ac, offset, direction, plane, velocity, limit);
    };
    if ((wp::isfinite(lo) && compare(lo) < 0) || (wp::isfinite(hi) && compare(hi) > 0))
        return wp::vec2(0.f);
    if constexpr (!StoreTimes)
        return wp::vec2(0.f, 1.f);
    const float t = rounded_plane_parameter(plane, velocity, compare);
    return wp::vec2(t, wp::isfinite(t) ? 1.f : -1.f);
}

template <bool StoreTimes>
CUDA_CALLABLE inline wp::vec2 triangle_time(wp::vec3 origin, wp::vec3 direction,
                                           wp::vec3 a, wp::vec3 b, wp::vec3 c,
                                           float lo, float hi) {
    const auto ab = wp::vec3d(b) - wp::vec3d(a);
    const auto ac = wp::vec3d(c) - wp::vec3d(a);
    const auto offset = wp::vec3d(a) - wp::vec3d(origin);
    const auto dir = wp::vec3d(direction);
    const auto normal = wp::cross(ab, ac);
    const double velocity = wp::dot(normal, dir);
    const double plane = wp::dot(normal, offset);

    // Round each infinity norm up to a power of two using its exponent.
    // Six terms at 2^-47 times the permanent give the 2^-44 bound.
    const auto exponent = [](double value) {
#if defined(__CUDA_ARCH__)
        return (__double2hiint(value) >> 20) & 0x7ff;
#else
        uint64_t bits;
        memcpy(&bits, &value, sizeof(bits));
        return int((bits >> 52) & 0x7ff);
#endif
    };
    const auto norm_exponent = [&](const wp::vec3d &v) {
        return wp::max(exponent(v[0]), wp::max(exponent(v[1]), exponent(v[2])));
    };
    // Three upward-rounded norm exponents plus five guard bits bound
    // the norm product by 256 times the determinant magnitude.
    const int scale = norm_exponent(ab) + norm_exponent(ac) - 2 * 1023;
    if (scale + norm_exponent(dir) <= exponent(velocity) + 5 &&
        scale + norm_exponent(offset) <= exponent(plane) + 5) {
        wp::vec2 event;
        if (filter_plane_event<StoreTimes>(fast_plane_quotient(plane, velocity), lo, hi, event))
            return event;
    }
    return refine_triangle_time<StoreTimes>(origin, direction, a, b, c, lo, hi);
}

template <bool HalfOpen, bool StoreTimes>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 refine_triangle_edges(wp::vec3 origin, wp::vec3 direction,
                               wp::vec3 a, wp::vec3 b, wp::vec3 c,
                               int axis, float lo, float hi) {
    const auto o = wp::vec3d(ray_frame_vertex(origin, axis));
    const auto d = wp::vec3d(ray_frame_vertex(direction, axis));
    const auto u = wp::vec3d(ray_frame_vertex(a, axis)) - o;
    const auto v = wp::vec3d(ray_frame_vertex(b, axis)) - o;
    const auto w = wp::vec3d(ray_frame_vertex(c, axis)) - o;
    const double sx = d[0] / d[2], sy = d[1] / d[2];
    const double x[3] = {u[0] - sx * u[2], v[0] - sx * v[2], w[0] - sx * w[2]};
    const double y[3] = {u[1] - sy * u[2], v[1] - sy * v[2], w[1] - sy * w[2]};
    const double e[3] = {cross2(x[1], y[1], x[2], y[2]),
                         cross2(x[2], y[2], x[0], y[0]),
                         cross2(x[0], y[0], x[1], y[1])};
    const bool positive = e[0] > 0.0 || e[1] > 0.0 || e[2] > 0.0;
    const bool negative = e[0] < 0.0 || e[1] < 0.0 || e[2] < 0.0;
    if (positive == negative)
        return wp::vec2(0.f);
    if constexpr (HalfOpen) {
        const double orientation = positive ? 1.0 : -1.0;
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3, k = (i + 2) % 3;
            if (e[i] == 0.0 && !owns_edge(x[j], y[j], x[k], y[k], orientation))
                return wp::vec2(0.f);
        }
    }
    return triangle_time<StoreTimes>(origin, direction, a, b, c, lo, hi);
}

template <bool HalfOpen, bool StoreTimes, class Ray>
CUDA_CALLABLE inline wp::vec2 filtered_triangle_crossing(const Ray &ray, float lo_t, float hi_t,
                                                         const wp::vec3 &a0, const wp::vec3 &b0,
                                                         const wp::vec3 &c0) {
    float x[3], y[3], z[3], uncertainty[3];
    const float sx = ray.shear[0], sy = ray.shear[1];
    constexpr float rounding = 8.0f * 1.1920928955078125e-7f;
    for (int i = 0; i < 3; ++i) {
        const wp::vec3 v = i == 0 ? a0 : i == 1 ? b0 : c0;
        const wp::vec3 frame = ray_frame_vertex(v, ray.dominant_axis);
        const float a = frame[0] - ray.frame_origin[0];
        const float b = frame[1] - ray.frame_origin[1];
        z[i] = frame[2] - ray.frame_origin[2];
        x[i] = a - sx * z[i];
        y[i] = b - sy * z[i];
        uncertainty[i] = rounding * wp::max(wp::abs(a) + wp::abs(sx * z[i]),
                                            wp::abs(b) + wp::abs(sy * z[i])) + 1.e-37f;
    }
    float e[3], error[3];
    bool positive = false, negative = false, uncertain = false;
    for (int i = 0; i < 3; ++i) {
        const int a = (i + 1) % 3, b = (i + 2) % 3;
        e[i] = x[a] * y[b] - y[a] * x[b];
        error[i] =
            rounding * (wp::abs(x[a] * y[b]) + wp::abs(y[a] * x[b])) +
            uncertainty[a] * (wp::abs(x[b]) + wp::abs(y[b]) + 2 * uncertainty[b]) +
            uncertainty[b] * (wp::abs(x[a]) + wp::abs(y[a]));
        const bool edge_positive = e[i] > error[i];
        const bool edge_negative = e[i] < -error[i];
        positive |= edge_positive;
        negative |= edge_negative;
        uncertain |= !(edge_positive || edge_negative);
    }
    if (positive && negative)
        return wp::vec2(0.f);
    if (uncertain)
        return refine_triangle_edges<HalfOpen, StoreTimes>(
            ray.origin, ray.direction, a0, b0, c0, ray.dominant_axis, lo_t, hi_t);
    if constexpr (!StoreTimes) {
        // The certified projected hit is a convex combination of the
        // three vertices. A forward interval containing all three depths
        // also contains the hit, even when a depth is exactly zero.
        if (hi_t == INFINITY && (lo_t == -INFINITY ||
            (lo_t == 0.f && ((ray.frame_direction[2] > 0.f && wp::min(z[0], wp::min(z[1], z[2])) >= 0.f) ||
                            (ray.frame_direction[2] < 0.f && wp::max(z[0], wp::max(z[1], z[2])) <= 0.f)))))
            return wp::vec2(0.f, 1.f);
        const float det = e[0] + e[1] + e[2];
        const float numerator = e[0] * z[0] + e[1] * z[1] + e[2] * z[2];
        const float denominator = det * static_cast<float>(ray.frame_direction[2]);
        const float t = numerator / denominator;
        const float num_error =
            rounding *
                (wp::abs(e[0] * z[0]) + wp::abs(e[1] * z[1]) + wp::abs(e[2] * z[2])) +
            error[0] * wp::abs(z[0]) + error[1] * wp::abs(z[1]) + error[2] * wp::abs(z[2]);
        const float den_error =
            wp::abs(ray.frame_direction[2]) * (error[0] + error[1] + error[2]) +
            rounding * wp::abs(denominator);
        if (wp::abs(denominator) > den_error && wp::isfinite(t)) {
            const float t_error =
                (num_error + wp::abs(t) * den_error) / (wp::abs(denominator) - den_error);
            if (wp::isfinite(t_error)) {
                if (t + t_error < lo_t || t - t_error > hi_t)
                    return wp::vec2(0.f);
                if constexpr (!StoreTimes) {
                    if (t - t_error >= lo_t && t + t_error <= hi_t)
                        return wp::vec2(0.f, 1.f);
                }
            }
        }
    }
    return triangle_time<StoreTimes>(ray.origin, ray.direction, a0, b0, c0, lo_t, hi_t);
}

template <class Ray>
CUDA_CALLABLE inline wp::vec2 triangle_crossing(const Ray &ray, float min_t, float max_t,
                                                const wp::vec3 &a, const wp::vec3 &b,
                                                const wp::vec3 &c, bool half_open, bool store_times) {
    if (half_open)
        return store_times ? filtered_triangle_crossing<true, true>(ray, min_t, max_t, a, b, c)
                           : filtered_triangle_crossing<true, false>(ray, min_t, max_t, a, b, c);
    return store_times ? filtered_triangle_crossing<false, true>(ray, min_t, max_t, a, b, c)
                       : filtered_triangle_crossing<false, false>(ray, min_t, max_t, a, b, c);
}

} // namespace bvh
