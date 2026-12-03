#pragma once
#include "../../../geometry/native/filtered_determinant.h"

namespace bvh {

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
double triangle_plane_determinant(const CoordinateDifference &a, const CoordinateDifference &b,
                                  const CoordinateDifference &c) {
    return wide_det3<false>(a, b, c).value;
}

template <class Ray>
CUDA_CALLABLE inline wp::vec2 triangle_crossing(const Ray &ray, float min_t, float max_t,
                                                const wp::vec3 &a0, const wp::vec3 &b0,
                                                const wp::vec3 &c0, bool half_open, bool store_times) {
    const float lo_t = min_t, hi_t = max_t;

    const auto triangle_t = [&](float &result) {
        // Reuse one predicate at both precisions. -1 asks for the double path.
        const auto solve = [&](auto zero) {
            using S = decltype(zero);
            S x[3], y[3], z[3], uncertainty[3], extent[3];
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
                    extent[i] = wp::abs(x[i]) + wp::abs(y[i]) + uncertainty[i];
                }
            }
            S e[3], edge_error = 0;
            bool positive = false, negative = false, uncertain = false;
            for (int i = 0; i < 3; ++i) {
                const int a = (i + 1) % 3, b = (i + 2) % 3;
                S error = 0;
                if constexpr (sizeof(S) == sizeof(float)) {
                    const S p = x[a] * y[b], q = y[a] * x[b];
                    e[i] = p - q;
                    // The absolute floor covers subnormal edge products and their sum.
                    error = rounding * (wp::abs(p) + wp::abs(q)) +
                            uncertainty[a] * extent[b] + uncertainty[b] * extent[a] + S(0x1p-126);
                    edge_error += error;
                } else {
                    e[i] = cross2(x[a], y[a], x[b], y[b]);
                }
                const bool edge_positive = e[i] > error;
                const bool edge_negative = e[i] < -error;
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
                    edge_error * wp::max(wp::abs(z[0]), wp::max(wp::abs(z[1]), wp::abs(z[2])));
                const S scale = wp::abs(denominator);
                // The extra ulp of scale encloses the time rounding boundaries.
                const S den_error =
                    wp::abs(ray.frame_direction[2]) * edge_error +
                    (rounding + 0x1p-23f) * scale;
                if (!(scale > wp::max(den_error, S(0x1p-126f))) || !wp::isfinite(num_error))
                    return -1;
                const DeterminantEstimate<float> plane{
                    denominator > 0 ? numerator : -numerator, num_error};
                const DeterminantEstimate<float> velocity{scale, den_error};
                const int lower = lo_t == -INFINITY ? 1 :
                    compare_plane_parameter<true>(plane, velocity, lo_t);
                const int upper = hi_t == INFINITY ? -1 :
                    compare_plane_parameter<true>(plane, velocity, hi_t);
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
                const CoordinateDifference ab{b0, a0}, ac{c0, a0};
                const CoordinateDifference offset{a0, ray.origin}, direction{ray.direction, {}};
                const double velocity = triangle_plane_determinant(ab, ac, direction);
                if (velocity == 0.0)
                    return 0; // Rounded projection can give a coplanar face a nonzero area.
                const double plane = triangle_plane_determinant(ab, ac, offset);
                const auto side = [&](double midpoint) {
                    const int sign = exact_plane_parameter(ab, ac, offset, direction, midpoint);
                    return velocity > 0.0 ? sign : -sign;
                };
                const float rounded = rounded_plane_parameter(plane, velocity, side);
                t = rounded;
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
