#pragma once
#include "../../../geometry/native/filtered_determinant.h"

namespace bvh {

// The two determinants use the original binary32 vertices and ray. The
// scaled permanent bounds the FP64 filter, and cancellation goes to the
// exact dyadic accumulator. The quotient enclosure in rounded_plane_parameter
// then certifies binary32 rounding, including at the overflow midpoint.
template <class Ray>
CUDA_CALLABLE inline wp::vec2 triangle_plane_crossing(const Ray &ray, const wp::vec3 &a,
                                                      const wp::vec3 &b, const wp::vec3 &c,
                                                      float lo, float hi, bool store_times) {
    const CoordinateDifference ab{b, a}, ac{c, a};
    const CoordinateDifference offset{a, ray.origin}, direction{ray.direction, {}};
    const auto velocity = wide_det3<false>(ab, ac, direction);
    if (velocity.value == 0.0)
        return wp::vec2(0.f);
    const auto plane = wide_det3<false>(ab, ac, offset);
    const auto compare = [&](double limit) {
        return plane_parameter_side(ab, ac, offset, direction, plane, velocity, limit);
    };
    if ((wp::isfinite(lo) && compare(lo) < 0) || (wp::isfinite(hi) && compare(hi) > 0))
        return wp::vec2(0.f);
    if (!store_times)
        return wp::vec2(0.f, 1.f);
    const float t = rounded_plane_parameter(plane, velocity, compare);
    return wp::vec2(t, wp::isfinite(t) ? 1.f : -1.f);
}

template <class Ray>
CUDA_CALLABLE inline wp::vec2 triangle_crossing(const Ray &ray, float min_t, float max_t,
                                                const wp::vec3 &a0, const wp::vec3 &b0,
                                                const wp::vec3 &c0, bool half_open, bool store_times) {
    const float lo_t = min_t, hi_t = max_t;

    enum class Crossing { miss, hit, refine_edges, refine_time };
    const auto solve = [&](auto zero) {
        using S = decltype(zero);
        S x[3], y[3], z[3], uncertainty[3];
        const S sx = sizeof(S) == sizeof(float) ? static_cast<S>(ray.shear[0])
                                                : static_cast<S>(ray.frame_direction[0]) /
                                                      static_cast<S>(ray.frame_direction[2]);
        const S sy = sizeof(S) == sizeof(float) ? static_cast<S>(ray.shear[1])
                                                : static_cast<S>(ray.frame_direction[1]) /
                                                      static_cast<S>(ray.frame_direction[2]);
        constexpr float rounding = 8.0f * 1.1920928955078125e-7f;
        for (int i = 0; i < 3; ++i) {
            const wp::vec3 v = i == 0 ? a0 : i == 1 ? b0 : c0;
            const wp::vec3 frame = ray_frame_vertex(v, ray.dominant_axis);
            const S a = static_cast<S>(frame[0]) - static_cast<S>(ray.frame_origin[0]);
            const S b = static_cast<S>(frame[1]) - static_cast<S>(ray.frame_origin[1]);
            z[i] = static_cast<S>(frame[2]) - static_cast<S>(ray.frame_origin[2]);
            x[i] = a - sx * z[i];
            y[i] = b - sy * z[i];
            if constexpr (sizeof(S) == sizeof(float)) {
                uncertainty[i] = rounding * wp::max(wp::abs(a) + wp::abs(sx * z[i]),
                                                    wp::abs(b) + wp::abs(sy * z[i])) +
                                 static_cast<S>(1.e-37f);
            }
        }
        S e[3], error[3];
        bool positive = false, negative = false, uncertain = false;
        for (int i = 0; i < 3; ++i) {
            const int a = (i + 1) % 3, b = (i + 2) % 3;
            if constexpr (sizeof(S) == sizeof(float)) {
                e[i] = x[a] * y[b] - y[a] * x[b];
                error[i] =
                    rounding * (wp::abs(x[a] * y[b]) + wp::abs(y[a] * x[b])) +
                    uncertainty[a] * (wp::abs(x[b]) + wp::abs(y[b]) + 2 * uncertainty[b]) +
                    uncertainty[b] * (wp::abs(x[a]) + wp::abs(y[a]));
            } else {
                e[i] = cross2(x[a], y[a], x[b], y[b]);
                error[i] = 0;
            }
            const bool edge_positive = e[i] > error[i];
            const bool edge_negative = e[i] < -error[i];
            positive |= edge_positive;
            negative |= edge_negative;
            if constexpr (sizeof(S) == sizeof(float))
                uncertain |= !(edge_positive || edge_negative);
        }
        if (positive && negative)
            return Crossing::miss;
        if constexpr (sizeof(S) == sizeof(float)) {
            if (uncertain)
                return Crossing::refine_edges;
            if (store_times)
                return Crossing::refine_time;

            const S det = e[0] + e[1] + e[2];
            const S numerator = e[0] * z[0] + e[1] * z[1] + e[2] * z[2];
            const S denominator = det * static_cast<S>(ray.frame_direction[2]);
            const S t = numerator / denominator;
            const S num_error =
                rounding *
                    (wp::abs(e[0] * z[0]) + wp::abs(e[1] * z[1]) + wp::abs(e[2] * z[2])) +
                error[0] * wp::abs(z[0]) + error[1] * wp::abs(z[1]) + error[2] * wp::abs(z[2]);
            const S den_error =
                wp::abs(ray.frame_direction[2]) * (error[0] + error[1] + error[2]) +
                rounding * wp::abs(denominator);
            if (!(wp::abs(denominator) > den_error) || !wp::isfinite(t))
                return Crossing::refine_edges;
            const S t_error =
                (num_error + wp::abs(t) * den_error) / (wp::abs(denominator) - den_error);
            if (!wp::isfinite(t_error))
                return Crossing::refine_edges;
            if (t + t_error < lo_t || t - t_error > hi_t)
                return Crossing::miss;
            if (t - t_error < lo_t || t + t_error > hi_t)
                return Crossing::refine_edges;
            return Crossing::hit;
        } else {
            // Mixed signs have already been rejected. The determinant
            // vanishes only when all three projected edges vanish.
            if (!positive && !negative)
                return Crossing::miss; // Parallel/coplanar faces have no isolated crossing.
            // Resolve ownership while the shared projected edges are live.
            const S orientation = positive ? 1 : -1;
            for (int i = 0; i < 3; ++i) {
                if (half_open && e[i] == 0) {
                    const int a = (i + 1) % 3, b = (i + 2) % 3;
                    if (!owns_edge(x[a], y[a], x[b], y[b], orientation))
                        return Crossing::miss;
                }
            }
            return Crossing::refine_time;
        }
    };
    auto crossing = solve(0.0f);
    if (crossing == Crossing::refine_edges)
        crossing = solve(0.0);
    if (crossing == Crossing::refine_time)
        return triangle_plane_crossing(ray, a0, b0, c0, lo_t, hi_t, store_times);
    return wp::vec2(0.f, crossing == Crossing::hit ? 1.f : 0.f);
}

} // namespace bvh
