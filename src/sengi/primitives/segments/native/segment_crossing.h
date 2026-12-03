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
    DeterminantAccumulator<false> expansion;
    for (int group = first; group < end; ++group) {
        // Expand (a - origin - limit * direction) × (b - a) in raw FP32 products.
        const wp::vec2 u = group == 0 ? a : group < 3 ? wp::vec2(origin[0], origin[1])
                                                     : wp::vec2(direction[0], direction[1]);
        const wp::vec2 v = group == 2 || group == 4 ? a : b;
        const double scale = group == 1 ? -1.0 : group < 3 ? 1.0 : group == 3 ? -limit : limit;
        expansion.add_product(double(u[0]) * v[1], scale);
        expansion.add_product(-double(u[1]) * v[0], scale);
    }
    if constexpr (Estimate)
        return expansion.estimate();
    return expansion.sign();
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
    const double plane = segment_parameter_residual<true>(a, b, origin, direction, 0.0, false);
    const double slope = segment_parameter_residual<true>(a, b, origin, direction, 0.0, true);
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

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 segment_wide_axis_time(float coordinate, float origin, float direction) {
    const double time = (double(coordinate) - origin) / direction;
    // Differences of FP32 coordinates and the quotient are normal in FP64.
    const double allowance = 0x1p-50 * wp::abs(time);
    const float lower = float(time - allowance);
    const float upper = float(time + allowance);
    if (lower != upper)
        return wp::vec2(0.f);
    return wp::vec2(lower, wp::isfinite(lower) ? 1.f : -1.f);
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
            const float coordinate = vertical ? a[0] : a[1];
            const float start = vertical ? origin[0] : origin[1];
            const float component = vertical ? direction[0] : direction[1];
            const float smaller = wp::min(wp::abs(coordinate), wp::abs(start));
            const float larger = wp::max(wp::abs(coordinate), wp::abs(start));
            // Similar coordinate magnitudes keep the exact displacement
            // within 46 significant bits, including a possible carry.
            // A time midpoint times a binary32 direction has at most 49.
            // Unless equal, their gap exceeds the binary64 division error.
            if (smaller == 0.f || smaller >= 0x1p-20f * larger) {
                const double offset = double(coordinate) - double(start);
                const float offset32 = static_cast<float>(offset);
                const float time =
                    double(offset32) == offset && wp::abs(component) >= 0x1p-126f
                        ? offset32 / component : float(offset / double(component));
                return wp::vec2(time, wp::isfinite(time) ? 1.f : -1.f);
            }
            const auto wide = segment_wide_axis_time(coordinate, start, component);
            if (wide[1] != 0.f)
                return wide;
            // The common exact residual decides an unresolved midpoint.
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
