#pragma once
#include "../../../geometry/native/filtered_determinant.h"

namespace bvh {

struct CompensatedSum {
    double head;
    double tail;
};

CUDA_CALLABLE inline CompensatedSum segment_two_sum(double a, double b) {
#if defined(__CUDA_ARCH__)
    const double head = __dadd_rn(a, b);
    const double share = __dsub_rn(head, a);
    return {head, __dadd_rn(__dsub_rn(a, __dsub_rn(head, share)), __dsub_rn(b, share))};
#else
    const double head = a + b;
    const double share = head - a;
    return {head, (a - (head - share)) + (b - share)};
#endif
}

CUDA_CALLABLE inline double segment_side(wp::vec2 a, wp::vec3 o, wp::vec3 d) {
    const auto x = segment_two_sum(double(a[0]) * d[1], -double(o[0]) * d[1]);
    const auto y = segment_two_sum(double(o[1]) * d[0], -double(a[1]) * d[0]);
    const auto upper = segment_two_sum(x.head, y.head);
    const auto lower = segment_two_sum(x.tail, y.tail);
    const auto sum = segment_two_sum(upper.head, lower.head);
    return sum.head + (sum.tail + upper.tail + lower.tail);
}

CUDA_CALLABLE inline int segment_dyadic_digit(double term, int bit) {
    if (term == 0.0)
        return 0;
    uint64_t bits;
    memcpy(&bits, &term, sizeof(bits));
    const int offset = int((bits >> 52) & 0x7ff) - 1023 - 52 - bit;
    if (offset >= 16 || offset <= -53)
        return 0;
    const uint64_t mantissa = (bits & 0xfffffffffffffull) | 0x10000000000000ull;
    const int digit = int(uint16_t(offset >= 0 ? mantissa << offset : mantissa >> -offset));
    return bits >> 63 ? -digit : digit;
}

template <bool Estimate>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
double segment_parameter_residual(wp::vec2 a, wp::vec2 b, wp::vec3 origin,
                                   wp::vec3 direction, double limit, bool velocity) {
    const int first = velocity ? 3 : 0;
    const int end = !velocity && limit == 0.0 ? 3 : 5;
    if (velocity)
        limit = -1.0;
    int carry = 0;
    double result = 0.0, place = 0x1p-464;
    #pragma unroll 1
    for (int bit = -464; bit < 400; bit += 16) {
        int sum = carry;
        #pragma unroll 1
        for (int group = first; group < end; ++group) {
            // N = b-a. Expand (a-origin-limit*direction) × N in raw FP32 products.
            const wp::vec2 u = group == 0 ? a : group < 3 ? wp::vec2(origin[0], origin[1])
                                                                             : wp::vec2(direction[0], direction[1]);
            const wp::vec2 v = group == 2 || group == 4 ? a : b;
            const double scale = group == 1 ? -1.0 : group < 3 ? 1.0 : group == 3 ? -limit : limit;
            const double x = double(u[0]) * v[1], y = -double(u[1]) * v[0];
#if defined(__CUDA_ARCH__)
            const double p = __dmul_rn(x, scale), q = __dmul_rn(y, scale);
#else
            const double p = x * scale, q = y * scale;
#endif
            sum += segment_dyadic_digit(p, bit) + segment_dyadic_digit(fma(x, scale, -p), bit);
            sum += segment_dyadic_digit(q, bit) + segment_dyadic_digit(fma(y, scale, -q), bit);
        }
        const int word = int(int16_t(uint16_t(sum)));
        carry = (sum + 32768) >> 16;
        if constexpr (Estimate) {
            result += double(word) * place;
            place *= 0x1p16;
        } else if (word != 0) {
            result = word > 0 ? 1.0 : -1.0;
        }
    }
    return result;
}

template <bool StoreTimes>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 segment_exact_crossing(wp::vec2 a, wp::vec2 b, wp::vec3 origin,
                                 wp::vec3 direction, bool positive, float lo, float hi) {
    const auto side = [&](double limit) {
        const int residual = int(segment_parameter_residual<false>(a, b, origin, direction, limit, false));
        return positive ? residual : -residual;
    };
    if (lo == hi)
        return side(lo) == 0 ? wp::vec2(StoreTimes ? lo : 0.f, 1.f) : wp::vec2(0.f);
    if ((wp::isfinite(lo) && side(lo) < 0) || (wp::isfinite(hi) && side(hi) > 0))
        return wp::vec2(0.f);
    if constexpr (!StoreTimes)
        return wp::vec2(0.f, 1.f);
    const DeterminantEstimate<double> plane{
        segment_parameter_residual<true>(a, b, origin, direction, 0.0, false), 0.0};
    const DeterminantEstimate<double> slope{
        segment_parameter_residual<true>(a, b, origin, direction, 0.0, true), 0.0};
    const float t = rounded_plane_parameter(plane, slope, side);
    return wp::vec2(t, wp::isfinite(t) ? 1.f : -1.f);
}

template <bool HalfOpen, bool StoreTimes>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 segment_ambiguous_crossing(wp::vec2 a, wp::vec2 b, wp::vec3 origin,
                                    wp::vec3 direction, float lo, float hi) {
    const double dx = direction[0], dy = direction[1];
    const double ax = double(a[0]) - origin[0], ay = double(a[1]) - origin[1];
    const double bx = double(b[0]) - origin[0], by = double(b[1]) - origin[1];
    // Differences and products of finite binary32 inputs are within the
    // normal binary64 range. Allow for their rounding and the subtraction
    // independently of cancellation in the determinant.
    constexpr double error_factor = 0x1p-46;
    const auto signed_side = [&](wp::vec2 endpoint, double x, double y) {
        const double p = x * dy, q = y * dx;
        const double side = p - q;
        return wp::abs(side) > error_factor * (wp::abs(p) + wp::abs(q))
            ? side : segment_side(endpoint, origin, direction);
    };
    const double sa = signed_side(a, ax, ay), sb = signed_side(b, bx, by);
    if constexpr (HalfOpen) {
        if ((sa > 0.0) == (sb > 0.0))
            return wp::vec2(0.f);
    } else if (sa == sb || (sa > 0.0 && sb > 0.0) || (sa < 0.0 && sb < 0.0)) {
        return wp::vec2(0.f);
    }
    const bool positive = sa > sb;
    const double sign = positive ? 1.0 : -1.0;
    const double ex = double(b[0]) - a[0], ey = double(b[1]) - a[1];
    const double p = ax * ey, q = ay * ex, u = dx * ey, v = dy * ex;
    const double permanent = wp::abs(p) + wp::abs(q);
    const double velocity_permanent = wp::abs(u) + wp::abs(v);
    const DeterminantEstimate<double> plane{sign * (p - q), error_factor * permanent};
    const DeterminantEstimate<double> slope{sign * (u - v), error_factor * velocity_permanent};
    const bool finite_lo = wp::isfinite(lo), finite_hi = wp::isfinite(hi);
    const int lower = finite_lo ? compare_plane_parameter(plane, slope, double(lo)) : 1;
    const int upper = finite_hi ? compare_plane_parameter(plane, slope, double(hi)) : -1;
    if (lower < 0 || upper > 0)
        return wp::vec2(0.f);
    if (lower != 0 && upper != 0) {
        if constexpr (!StoreTimes)
            return wp::vec2(0.f, 1.f);
        if (wp::abs(plane.value) > 0.5 * permanent && slope.value > 0.5 * velocity_permanent) {
            const double t = plane.value / slope.value;
            const double allowance = 0x1p-41 * wp::abs(t);
            const float rounded = float(t - allowance);
            if (rounded == float(t + allowance))
                return wp::vec2(rounded, wp::isfinite(rounded) ? 1.f : -1.f);
        }
    }
    return segment_exact_crossing<StoreTimes>(a, b, origin, direction, positive, lo, hi);
}

template <bool HalfOpen, bool StoreTimes, typename Ray, typename Data>
CUDA_CALLABLE inline wp::vec2 segment_intersection(const Ray &ray, float minimum, float maximum,
                                                   const Data &data, int slot) {
    const auto origin = ray.origin, direction = ray.direction;
    const wp::vec2 a = data.a[slot], b = data.b[slot];
    // Filter endpoint signs; uncertain signs retain the double predicate.
    // Four rounded operations per term are bounded by 16u times the sum
    // of product magnitudes; padding also covers gradual underflow/FTZ.
    const float fax = a[0] - origin[0], fay = a[1] - origin[1];
    const float fbx = b[0] - origin[0], fby = b[1] - origin[1];
    const float ap = fax * direction[1], aq = fay * direction[0];
    const float bp = fbx * direction[1], bq = fby * direction[0];
    const float fa = ap - aq, fb = bp - bq;
    const float padding =
        4.70197740328915e-38f * (wp::abs(direction[0]) + wp::abs(direction[1]) + wp::abs(fax) +
                                 wp::abs(fay) + wp::abs(fbx) + wp::abs(fby) + 1.f);
    const float ea = 9.5367431640625e-7f * (wp::abs(ap) + wp::abs(aq)) + padding;
    const float eb = 9.5367431640625e-7f * (wp::abs(bp) + wp::abs(bq)) + padding;
    const float shared_error = ea + eb;
    if ((fa > shared_error && fb > shared_error) || (fa < -shared_error && fb < -shared_error))
        return wp::vec2(0.f, 0.f);
    const bool interior =
        (fa > shared_error && fb < -shared_error) || (fa < -shared_error && fb > shared_error);
    // Certify the original interval expressions; uncertain signs,
    // bounds and overflow retain the double predicate.
    bool certified = false;
    if (interior) {
        const float ex = b[0] - a[0], ey = b[1] - a[1];
        const float dp = direction[0] * ey, dq = direction[1] * ex;
        const float np = fax * ey, nq = fay * ex;
        const float sign = fa < 0.f ? -1.f : 1.f;
        const float scale = sign * (dp - dq), numerator = sign * (np - nq);
        const float ed = 9.5367431640625e-7f * (wp::abs(dp) + wp::abs(dq)) +
                         4.70197740328915e-38f * (wp::abs(direction[0]) + wp::abs(direction[1]) +
                                                  wp::abs(ex) + wp::abs(ey) + 1.f);
        const float en =
            9.5367431640625e-7f * (wp::abs(np) + wp::abs(nq)) +
            4.70197740328915e-38f * (wp::abs(fax) + wp::abs(fay) + wp::abs(ex) + wp::abs(ey) + 1.f);
        if (scale > ed) {
            const float low = minimum * scale, high = maximum * scale;
            const float el = en + wp::abs(minimum) * ed +
                             2.384185791015625e-7f * (wp::abs(numerator) + wp::abs(low)) +
                             4.70197740328915e-38f * (wp::abs(minimum) + scale + 1.f);
            const float eh = en + wp::abs(maximum) * ed +
                             2.384185791015625e-7f * (wp::abs(numerator) + wp::abs(high)) +
                             4.70197740328915e-38f * (wp::abs(maximum) + scale + 1.f);
            certified = (minimum == -INFINITY || numerator - low > el) &&
                        (maximum == INFINITY || high - numerator > eh);
            if (certified && !StoreTimes)
                return wp::vec2(0.f, 1.f);
        }
    }
    if (certified && StoreTimes) {
        const bool vertical = a[0] == b[0], horizontal = a[1] == b[1];
        if (vertical || horizontal) {
            const double edge = double(vertical ? b[1] : b[0]) - double(vertical ? a[1] : a[0]);
            // Only exact FP64 power-of-two factors cancel without rounding.
            uint64_t bits;
            memcpy(&bits, &edge, 8);
            if ((bits & 0x7fffffffffffffffull) != 0 && (bits & 0x000fffffffffffffull) == 0) {
                const double offset =
                    double(vertical ? a[0] : a[1]) - double(vertical ? origin[0] : origin[1]);
                const float component = vertical ? direction[0] : direction[1];
                const float offset32 = static_cast<float>(offset);
                const float result =
                    double(offset32) == offset && wp::abs(component) >= 1.1754943508222875e-38f
                        ? offset32 / component
                        : static_cast<float>(offset / double(component));
                if (wp::isfinite(result) && wp::abs(result) >= 1.1754943508222875e-38f)
                    return wp::vec2(result, 1.f);
            }
            // Other axis-aligned times need an explicit rounding decision.
            certified = false;
        }
    }
    if (!certified)
        return segment_ambiguous_crossing<HalfOpen, StoreTimes>(a, b, origin, direction, minimum, maximum);
    const double ex = double(b[0]) - a[0], ey = double(b[1]) - a[1];
    const double ax = double(a[0]) - origin[0], ay = double(a[1]) - origin[1];
    const double denominator = double(direction[0]) * ey - double(direction[1]) * ex;
    const float t = float((ax * ey - ay * ex) / denominator);
    return wp::vec2(t, wp::isfinite(t) ? 1.f : -1.f);
}

template <typename Ray, typename Data>
CUDA_CALLABLE inline wp::vec2 segment_intersection(const Ray &ray, float minimum, float maximum,
                                                   const Data &data, int slot, bool half_open,
                                                   bool store_times) {
    if (half_open)
        return store_times ? segment_intersection<true, true>(ray, minimum, maximum, data, slot)
                           : segment_intersection<true, false>(ray, minimum, maximum, data, slot);
    return store_times ? segment_intersection<false, true>(ray, minimum, maximum, data, slot)
                       : segment_intersection<false, false>(ray, minimum, maximum, data, slot);
}

} // namespace bvh
