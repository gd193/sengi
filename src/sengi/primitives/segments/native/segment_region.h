#pragma once
#include "builtin.h"
#include "../../../util/native/compensated.h"

namespace bvh {

template <typename A>
CUDA_CALLABLE inline bool segment_intersects(const wp::vec3 &a, const wp::vec3 &b,
                                              const wp::vec3 &lo, const wp::vec3 &hi) {
    using V = typename A::value_type;
    struct Endpoint { V numerator, denominator; };
    const auto zero = A::from_float(0.0f), one = A::from_float(1.0f);
    Endpoint enter{zero, one}, leave{one, one};
    // Compare slab ratios by their signed cross products. Positive
    // denominators preserve order and avoid rounding two independent
    // quotients at a closed contact.
    const auto less = [&](Endpoint x, Endpoint y) {
        return A::less(A::mul(x.numerator, y.denominator), A::mul(y.numerator, x.denominator));
    };
    for (unsigned axis = 0; axis < 3; ++axis) {
        const auto origin = A::from_float(a[axis]);
        const auto direction = A::sub(A::from_float(b[axis]), origin);
        if (A::is_zero(direction)) {
            if (a[axis] < lo[axis] || a[axis] > hi[axis])
                return false;
            continue;
        }
        const auto lower = A::from_float(lo[axis]), upper = A::from_float(hi[axis]);
        const bool forward = A::less(zero, direction);
        const auto denominator = forward ? direction : A::neg(direction);
        const Endpoint first{forward ? A::sub(lower, origin) : A::sub(origin, upper), denominator};
        const Endpoint last{forward ? A::sub(upper, origin) : A::sub(origin, lower), denominator};
        enter = less(enter, first) ? first : enter;
        leave = less(last, leave) ? last : leave;
        if (less(leave, enter))
            return false;
    }
    return true;
}

} // namespace bvh
