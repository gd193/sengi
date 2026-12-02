#pragma once
#include "../../../geometry/native/filtered_determinant.h"

namespace bvh {

template <bool HalfOpen, bool StoreTimes>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 refine_segment_crossing(wp::vec3 origin, wp::vec3 direction, wp::vec2 a, wp::vec2 b,
                                 float lo, float hi, bool interior) {
    const wp::vec3 start(a[0], a[1], 0.f), end(b[0], b[1], 0.f);
    const CoordinateDifference edge{end, start}, offset{start, origin}, dir{direction, {}};
    const auto velocity = wide_det2(dir, edge);
    if (velocity.value == 0.0)
        return wp::vec2(0.f);
    if (!interior) {
        const double sa = wide_det2(offset, dir).value;
        const double sb = wide_det2({end, origin}, dir).value;
        if constexpr (HalfOpen) {
            if (!((sa <= 0.0 && sb > 0.0) || (sb <= 0.0 && sa > 0.0)))
                return wp::vec2(0.f);
        } else {
            if ((sa > 0.0 && sb > 0.0) || (sa < 0.0 && sb < 0.0))
                return wp::vec2(0.f);
        }
    }
    const auto plane = wide_det2(offset, edge);
    const auto compare = [&](double limit) {
        const int filtered = compare_plane_parameter(plane, velocity, limit);
        const int sign = filtered != 0 ? filtered : exact_line_parameter(offset, dir, edge, limit);
        return velocity.value > 0.0 ? sign : -sign;
    };
    if ((wp::isfinite(lo) && compare(lo) < 0) || (wp::isfinite(hi) && compare(hi) > 0))
        return wp::vec2(0.f);
    if constexpr (!StoreTimes)
        return wp::vec2(0.f, 1.f);
    const float t = rounded_plane_parameter(plane, velocity, compare);
    return wp::vec2(t, wp::isfinite(t) ? 1.f : -1.f);
}

template <bool HalfOpen, bool StoreTimes, typename Ray, typename Data>
CUDA_CALLABLE inline wp::vec2 filtered_segment_intersection(const Ray &ray, float minimum, float maximum,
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
    if constexpr (StoreTimes) {
        if (certified) {
            const bool vertical = a[0] == b[0], horizontal = a[1] == b[1];
            if (vertical || horizontal) {
                const float point = vertical ? a[0] : a[1], base = vertical ? origin[0] : origin[1];
                const float offset = point - base;
                const float tail = offset - point;
                // TwoSum certifies an exact binary32 offset regardless of
                // the segment length or the exponent gap to the origin.
                const float error = (point - (offset - tail)) - (base + tail);
                const float component = vertical ? direction[0] : direction[1];
                if (error == 0.f && wp::abs(component) >= 0x1p-126f) {
#if defined(__CUDA_ARCH__)
                    const float t = __fdiv_rn(offset, component);
#else
                    const float t = offset / component;
#endif
                    if (wp::isfinite(t) && wp::abs(t) >= 0x1p-126f)
                        return wp::vec2(t, 1.f);
                }
            }
        }
    }
    if (interior) {
        const wp::vec3 start(a[0], a[1], 0.f), end(b[0], b[1], 0.f);
        const auto edge = (CoordinateDifference{end, start}).value<double>();
        const auto offset = (CoordinateDifference{start, origin}).value<double>();
        const auto velocity = estimate_det2(wp::vec3d(direction), edge);
        const auto plane = estimate_det2(offset, edge);
        if (velocity.error <= 0x1p-36 * wp::abs(velocity.value) &&
            plane.error <= 0x1p-36 * wp::abs(plane.value)) {
            wp::vec2 event;
            if (filter_plane_event<StoreTimes>(fast_plane_quotient(plane.value, velocity.value),
                                               minimum, maximum, event))
                return event;
        }
    }
    return refine_segment_crossing<HalfOpen, StoreTimes>(
        origin, direction, a, b, minimum, maximum, interior);
}

template <typename Ray, typename Data>
CUDA_CALLABLE inline wp::vec2 segment_intersection(const Ray &ray, float minimum, float maximum,
                                                   const Data &data, int slot, bool half_open,
                                                   bool store_times) {
    if (half_open)
        return store_times ? filtered_segment_intersection<true, true>(ray, minimum, maximum, data, slot)
                           : filtered_segment_intersection<true, false>(ray, minimum, maximum, data, slot);
    return store_times ? filtered_segment_intersection<false, true>(ray, minimum, maximum, data, slot)
                       : filtered_segment_intersection<false, false>(ray, minimum, maximum, data, slot);
}

} // namespace bvh
