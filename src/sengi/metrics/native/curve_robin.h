#pragma once
#include "../../geometry/native/filtered_determinant.h"

namespace bvh {

// For an interior projection the squared distance is the squared height.
// The two dot tests use separate anchors to preserve short endpoint offsets.
template <typename Vec, typename Scalar>
CUDA_CALLABLE inline Scalar curve_nearest_score(const Vec &a, const Vec &b, const Vec &tangent,
                                                Scalar endpoint2, Scalar height) {
    return (wp::dot(a, tangent) > Scalar(0)) != (wp::dot(b, tangent) > Scalar(0))
        ? height * height : endpoint2;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
float refine_curve_robin(wp::vec2 p, wp::vec2 a, wp::vec2 b, float mu, float best) {
    const wp::vec2d from_a = wp::vec2d(p) - wp::vec2d(a);
    const wp::vec2d from_b = wp::vec2d(p) - wp::vec2d(b);
    const wp::vec2d edge = wp::vec2d(b) - wp::vec2d(a);
    const double a2 = wp::dot(from_a, from_a), b2 = wp::dot(from_b, from_b);
    double h = 0.0;
    if (wp::dot(edge, edge) > 0.0) {
        const CoordinateDifference ab{{b[0], b[1], 0.0f}, {a[0], a[1], 0.0f}};
        const CoordinateDifference ap{{p[0], p[1], 0.0f}, {a[0], a[1], 0.0f}};
        h = wp::abs(wide_det3<false>(ab, ap, {axis_direction(2), {}}, 0x1p-40).value) /
            wp::length(edge);
    }
    const double near2 = curve_nearest_score(from_a, from_b, edge, wp::min(a2, b2), h);
    const double far2 = wp::max(a2, b2);
    if (h == 0.0)
        return wp::min(best, float(near2));
    const double stationary2 = (2.0 * h) / double(mu);
    const double distance2 = wp::clamp(stationary2, near2, far2);
    // For packed binary32 inputs a nonzero squared distance is at least
    // 2^-856. An exponent above 700 therefore cannot improve a float cap.
    const double exponent = stationary2 / distance2;
    if (exponent > 700.0)
        return best;
    const double score = distance2 * wp::exp(exponent);
    return score < double(best) ? float(score) : best;
}

// Error-free residual of a normal float subtraction.
CUDA_CALLABLE inline float curve_difference_error(float a, float b, float difference) {
    const float tail = a - difference;
    return (a - (difference + tail)) + (tail - b);
}

CUDA_CALLABLE inline float curve_robin(wp::vec2 p, wp::vec2 a, wp::vec2 b, float mu, float best) {
    const wp::vec2 ap = p - a, bp = p - b, ab = b - a;
    const float a2 = wp::dot(ap, ap), b2 = wp::dot(bp, bp);
    const float far2 = wp::max(a2, b2);
    const bool axis_aligned = ab[0] == 0.0f || ab[1] == 0.0f;
    bool exact_edge = false;
    float h;
    if (axis_aligned) {
        h = ab[0] == 0.0f ? wp::abs(ap[0]) : wp::abs(ap[1]);
        if (h == 0.0f || (ab[0] == 0.0f && ab[1] == 0.0f)) {
            const float near2 = curve_nearest_score(ap, bp, ab, wp::min(a2, b2), h);
            return wp::min(best, near2);
        }
    } else {
        // Recover the low parts of both coordinate differences and the
        // rounded product. Only second-order error scales with the
        // permanent after the correction.
        const float ab2 = wp::dot(ab, ab);
        const float product = ab[1] * ap[0];
        const float head = fmaf(ab[0], ap[1], -product);
        const float tail = fmaf(-ab[1], ap[0], product);
        const float dax = curve_difference_error(b[0], a[0], ab[0]);
        const float day = curve_difference_error(b[1], a[1], ab[1]);
        exact_edge = dax == 0.0f && day == 0.0f;
        const float dpx = curve_difference_error(p[0], a[0], ap[0]);
        const float dpy = curve_difference_error(p[1], a[1], ap[1]);
        const float correction = tail + (dax * ap[1] - day * ap[0]) +
                                 (ab[0] * dpy - ab[1] * dpx);
        const float cross = head + correction;
        const float permanent = wp::abs(ab[0] * ap[1]) + wp::abs(product);
        if (!(wp::abs(cross) >= wp::max(0x1p-110f, 0x1p-19f * permanent) && ab2 >= 0x1p-100f)) {
            if ((p[0] == a[0] && p[1] == a[1]) || (p[0] == b[0] && p[1] == b[1]))
                return 0.0f;
            const float floor2 = curve_nearest_score(ap, bp, ab, wp::min(a2, b2), 0.0f);
            if (far2 < 0x1p+120f) {
                if (floor2 * 0.999999f > best)
                    return best;
                // The products of two binary32 differences are exact in
                // binary64 when the differences themselves are exact.
                if (cross == 0.0f && exact_edge && dpx == 0.0f && dpy == 0.0f &&
                    double(ab[0]) * double(ap[1]) == double(ab[1]) * double(ap[0]))
                    return wp::min(best, floor2);
            }
            return refine_curve_robin(p, a, b, mu, best);
        }
#if defined(__CUDA_ARCH__)
        const float inverse_length = __frsqrt_rn(ab2);
        h = wp::abs(fmaf(head, inverse_length, correction * inverse_length));
#else
        h = wp::abs(cross) / wp::sqrt(ab2);
#endif
    }
    if (h >= 0x1p-59f && far2 < 0x1p+120f) {
        // All distances have score at least 2e*h/mu. The gap between
        // 5.4 and 2e covers the certified height and product rounding.
        if (5.4f * h > mu * best)
            return best;
        const float near2 = curve_nearest_score(ap, bp, ab, wp::min(a2, b2), h);
        if (near2 * 0.999999f > best)
            return best;
        const float stationary2 = (2.0f * h) / mu;
        const float distance2 = wp::clamp(stationary2, near2, far2);
        const float exponent = wp::min(stationary2 / distance2, 80.0f);
        // At high exponent the far endpoint minimizes the objective.
        // Keep the first three positive powers of x in exp(x) and use
        // d*x = stationary2 to get a lower bound before exponentiating.
        if (exponent > 2.0f &&
            stationary2 * (0.999f + exponent * (0.499f + 0.166f * exponent)) > best)
            return best;
        float score = distance2 * wp::exp(exponent);
        const float error = 0x1p-19f + 0x1p-20f * exponent;
        if (exponent <= (axis_aligned ? 3.0f : 1.75f)) {
            // Keeping a rounded tie adds no more than the score's error.
            if (score >= best)
                return best;
            if (score < best * (1.0f - error))
                return score;
        } else if (score > best * (1.0f + error) && score < INFINITY) {
            return best;
        } else if (exponent <= 3.0f && exact_edge) {
            const wp::vec2 endpoint = a2 >= b2 ? a : b;
            const wp::vec2 offset = a2 >= b2 ? ap : bp;
            if (wp::abs(a2 - b2) > 0x1p-20f * distance2 &&
                curve_difference_error(p[0], endpoint[0], offset[0]) == 0.0f &&
                curve_difference_error(p[1], endpoint[1], offset[1]) == 0.0f) {
                // Recover the two division residuals before using the
                // far-endpoint score at a more sensitive exponent.
                const float residual = fmaf(-exponent, distance2, stationary2);
                const float stationary_tail = fmaf(-stationary2, mu, 2.0f * h);
                const float delta = fmaf(residual, mu, stationary_tail) / (mu * distance2);
                score = fmaf(score, delta, score);
                if (score >= best)
                    return best;
                if (score < best * (1.0f - error))
                    return score;
            }
        }
    }
    return refine_curve_robin(p, a, b, mu, best);
}

} // namespace bvh
