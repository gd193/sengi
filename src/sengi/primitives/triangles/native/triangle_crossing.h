#pragma once
#include "../../../geometry/native/determinant.h"

namespace bvh {

template <class Ray>
CUDA_CALLABLE inline wp::vec2 triangle_crossing(const Ray &ray, float min_t, float max_t,
                                                const wp::vec3 &a0, const wp::vec3 &b0,
                                                const wp::vec3 &c0, bool half_open, bool store_times) {
    const float lo_t = min_t, hi_t = max_t;

    const auto triangle_t = [&](float &result) {
        // Reuse one predicate at both precisions. -1 asks for the double path.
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
                return 0;
            if constexpr (sizeof(S) == sizeof(float)) {
                if (uncertain)
                    return -1;
            }
            S t;
            if constexpr (sizeof(S) == sizeof(float)) {
                const S det = e[0] + e[1] + e[2];
                const S numerator = e[0] * z[0] + e[1] * z[1] + e[2] * z[2];
                const S denominator = det * static_cast<S>(ray.frame_direction[2]);
                const S num_error =
                    rounding *
                        (wp::abs(e[0] * z[0]) + wp::abs(e[1] * z[1]) + wp::abs(e[2] * z[2])) +
                    error[0] * wp::abs(z[0]) + error[1] * wp::abs(z[1]) + error[2] * wp::abs(z[2]);
                const S den_error =
                    wp::abs(ray.frame_direction[2]) * (error[0] + error[1] + error[2]) +
                    rounding * wp::abs(denominator);
                const S scale = wp::abs(denominator);
                if (!(scale > wp::max(den_error, S(0x1p-126f))) || !wp::isfinite(num_error))
                    return -1;
                const S plane = denominator > 0 ? numerator : -numerator;
                const auto compare = [&](S endpoint) {
                    const S residual = fma(-endpoint, scale, plane);
                    // The FMA rounds only the residual. Allow for the
                    // error sum and for absolute error near underflow.
                    const S error = (num_error + wp::abs(endpoint) * den_error) *
                                        (S(1) + rounding) +
                                    rounding * wp::abs(residual) + S(1.e-37f);
                    return residual > error ? 1 : residual < -error ? -1 : 0;
                };
                const int lower = lo_t == -INFINITY ? 1 : compare(lo_t);
                const int upper = hi_t == INFINITY ? -1 : compare(hi_t);
                if (lower < 0 || upper > 0)
                    return 0;
                if (lower == 0 || upper == 0)
                    return -1;
                if (store_times) {
                    t = numerator / denominator;
                    if (!wp::isfinite(t) || t < lo_t || t > hi_t)
                        return -1;
                } else {
                    t = 0;
                }
            } else {
                // Mixed signs have already been rejected. The determinant
                // vanishes only when all three projected edges vanish.
                if (!positive && !negative)
                    return 0; // Parallel/coplanar faces have no isolated crossing.
                // Resolve ownership from the projected edges before interpolating depth.
                const S orientation = positive ? 1 : -1;
                for (int i = 0; i < 3; ++i) {
                    if (half_open && e[i] == 0) {
                        const int a = (i + 1) % 3, b = (i + 2) % 3;
                        if (!owns_edge(x[a], y[a], x[b], y[b], orientation))
                            return 0;
                    }
                }
                // Combine the scaled depths with the same sheared edges.
                const S det = e[0] + e[1] + e[2];
                const S numerator = e[0] * z[0] + e[1] * z[1] + e[2] * z[2];
                t = numerator / (det * static_cast<S>(ray.frame_direction[2]));
                // The closed interval applies to the reported FP32 time.
                const float rounded = static_cast<float>(t);
                if (rounded < lo_t || rounded > hi_t)
                    return 0;
            }
            result = static_cast<float>(t);
            return store_times && !wp::isfinite(result) ? -2 : 1;
        };
        const int fast = solve(0.0f);
        return fast == -1 ? solve(0.0) : fast;
    };

    float t = 0;
    const int hit = triangle_t(t);
    return wp::vec2(t, hit < 0 ? -1.f : static_cast<float>(hit));
}

} // namespace bvh
