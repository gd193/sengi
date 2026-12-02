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

template <bool HalfOpen, bool StoreTimes>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 segment_ambiguous_crossing(wp::vec2 a, wp::vec2 b, wp::vec3 origin,
                                    wp::vec3 direction, float lo, float hi) {
    const double sa = segment_side(a, origin, direction), sb = segment_side(b, origin, direction);
    if constexpr (HalfOpen) {
        if ((sa > 0.0) == (sb > 0.0))
            return wp::vec2(0.f);
    } else if (sa == sb || (sa > 0.0 && sb > 0.0) || (sa < 0.0 && sb < 0.0)) {
        return wp::vec2(0.f);
    }
    const bool x = wp::abs(direction[0]) >= wp::abs(direction[1]);
    const double base = x ? origin[0] : origin[1];
    const double za = double(x ? a[0] : a[1]) - base, zb = double(x ? b[0] : b[1]) - base;
    const double dz = x ? direction[0] : direction[1];
    const double p = sa * zb, q = -sb * za;
    const double denominator = (sa - sb) * dz;
    const double sign = denominator < 0.0 ? -1.0 : 1.0;
    const double permanent = wp::abs(p) + wp::abs(q);
    const DeterminantEstimate<double> plane{sign * (p + q), 0x1p-44 * permanent};
    const DeterminantEstimate<double> slope{wp::abs(denominator), 0x1p-44 * wp::abs(denominator)};
    const auto exact_side = [&](double limit) {
        const int residual = int(segment_parameter_residual<false>(a, b, origin, direction, limit, false));
        return sa > sb ? residual : -residual;
    };
    const auto bounded_side = [&](double limit) {
        const int result = compare_plane_parameter(plane, slope, limit);
        return result != 0 ? result : exact_side(limit);
    };
    if (lo == hi)
        return bounded_side(lo) == 0 ? wp::vec2(StoreTimes ? lo : 0.f, 1.f) : wp::vec2(0.f);
    if ((wp::isfinite(lo) && bounded_side(lo) < 0) || (wp::isfinite(hi) && bounded_side(hi) > 0))
        return wp::vec2(0.f);
    if constexpr (!StoreTimes)
        return wp::vec2(0.f, 1.f);
    if (wp::abs(plane.value) > 0.5 * permanent) {
        const double t = plane.value / slope.value;
        const double allowance = 0x1p-41 * wp::abs(t);
        const float rounded = float(t - allowance);
        if (rounded == float(t + allowance))
            return wp::vec2(rounded, wp::isfinite(rounded) ? 1.f : -1.f);
    }
    const DeterminantEstimate<double> exact_plane{
        segment_parameter_residual<true>(a, b, origin, direction, 0.0, false), 0.0};
    const DeterminantEstimate<double> velocity{
        segment_parameter_residual<true>(a, b, origin, direction, 0.0, true), 0.0};
    const float t = rounded_plane_parameter(exact_plane, velocity, exact_side);
    return wp::vec2(t, wp::isfinite(t) ? 1.f : -1.f);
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
    const auto refine = [&] {
        return segment_ambiguous_crossing<HalfOpen, StoreTimes>(
            a, b, origin, direction, minimum, maximum);
    };
    if (!interior)
        return refine();

    const bool vertical = a[0] == b[0];
    const bool axial = vertical || a[1] == b[1];
    constexpr float rounding = 0x1p-20f;
    float plane, scale, plane_error, scale_error;
    if (axial) {
        // The fixed coordinate cancels the edge length from the interval test.
        const float delta = vertical ? fax : fay;
        const float speed = vertical ? direction[0] : direction[1];
        plane = speed < 0.f ? -delta : delta;
        scale = wp::abs(speed);
        plane_error = rounding * wp::abs(delta) + 1.e-37f;
        scale_error = 0.f;
    } else {
        const float ex = b[0] - a[0], ey = b[1] - a[1];
        const float dp = direction[0] * ey, dq = direction[1] * ex;
        const float np = fax * ey, nq = fay * ex;
        const float sign = fa < 0.f ? -1.f : 1.f;
        plane = sign * (np - nq);
        scale = sign * (dp - dq);
        // The translated endpoint magnitudes bound the edge components.
        plane_error = rounding * (wp::abs(np) + wp::abs(nq)) + 2.f * padding;
        scale_error = rounding * (wp::abs(dp) + wp::abs(dq)) + 2.f * padding;
    }
    if (!(scale > scale_error) || !wp::isfinite(plane_error))
        return refine();
    const auto side = [&](float limit) {
        const float residual = fma(-limit, scale, plane);
        const float error = (plane_error + wp::abs(limit) * scale_error) *
                                (1.f + rounding) +
                            rounding * wp::abs(residual) + 1.e-37f;
        return residual > error ? 1 : residual < -error ? -1 : 0;
    };
    const int lower = minimum == -INFINITY ? 1 : side(minimum);
    const int upper = maximum == INFINITY ? -1 : side(maximum);
    if (lower < 0 || upper > 0)
        return wp::vec2(0.f);
    if (lower == 0 || upper == 0)
        return refine();
    if constexpr (!StoreTimes)
        return wp::vec2(0.f, 1.f);

    double numerator, denominator;
    if (axial) {
        const float delta = vertical ? fax : fay;
        numerator = vertical ? double(a[0]) - origin[0] : double(a[1]) - origin[1];
        denominator = vertical ? direction[0] : direction[1];
        if (double(delta) == numerator && scale >= 0x1p-126f && wp::abs(delta) >= 0x1p-126f) {
            const float t = delta / static_cast<float>(denominator);
            if (wp::isfinite(t) && wp::abs(t) >= 0x1p-126f)
                return wp::vec2(t, 1.f);
        }
    } else {
        const double ex = double(b[0]) - a[0], ey = double(b[1]) - a[1];
        const double ax = double(a[0]) - origin[0], ay = double(a[1]) - origin[1];
        numerator = ax * ey - ay * ex;
        denominator = double(direction[0]) * ey - double(direction[1]) * ex;
    }
    const double t = numerator / denominator;
    if (axial) {
        // Binary64 subtraction and division both round to nearest. If
        // their enclosure meets a binary32 midpoint, resolve it from
        // the input-coordinate determinants.
        const double error = 0x1p-50 * wp::abs(t);
        if (float(t - error) != float(t + error))
            return refine();
    }
    const float rounded = float(t);
    return wp::vec2(rounded, wp::isfinite(rounded) ? 1.f : -1.f);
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
