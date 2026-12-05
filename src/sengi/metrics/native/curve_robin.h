#pragma once
#include "builtin.h"
#include "../../geometry/native/box_distance.h"
#include "../../util/native/compensated.h"

namespace bvh {

template <typename A>
CUDA_CALLABLE inline float curve_robin(wp::vec2 p, wp::vec2 a, wp::vec2 b, float mu, float best) {
    const auto query = lift2<A>(p), first = lift2<A>(a), second = lift2<A>(b);
    const auto pa = vector_sub<A>(query, first), pb = vector_sub<A>(query, second);
    const auto edge = vector_sub<A>(second, first);
    const auto a2 = A::dot2(pa, pa), b2 = A::dot2(pb, pb);
    const auto length2 = A::dot2(edge, edge);
    const auto zero = A::from_float(0.0f);
    // The projected height inherits the cross-product bound divided by
    // the length. Near a cancellation the error scales with the permanent.
    const auto h = A::less(zero, length2) ? A::div(abs_value<A>(A::cross2(edge, pa)), A::sqrt(length2)) : zero;
    const bool interior = A::less(zero, A::dot2(pa, edge)) && A::less(A::dot2(pb, edge), zero);
    const auto near2 = interior ? A::mul(h, h) : min_value<A>(a2, b2);
    const auto far2 = max_value<A>(a2, b2);
    const auto lo = wp::min(a, b), hi = wp::max(a, b);
    // exp(x) is at least one for nonnegative x. The directed box score
    // also floors the witness to account for rounding in the height.
    const float lower = conservative_box_score(p, wp::vec3(lo[0], lo[1], 0.f),
                                                  wp::vec3(hi[0], hi[1], 0.f));
    if (lower > best)
        return best;
    if (A::is_zero(h))
        return wp::min(best, wp::max(lower, round_value<Round::nearest>(near2)));
    const auto stationary2 = A::div(A::mul(A::from_float(2.0f), h), A::from_float(mu));
    const auto distance2 = min_value<A>(max_value<A>(stationary2, near2), far2);
    // At the stationary distance squared the exponential's argument is one.
    const float score = !A::less(stationary2, near2) && !A::less(far2, stationary2)
        ? rounded_scaled_exp<A>(stationary2, A::from_float(1.0f))
        : rounded_scaled_exp<A>(distance2, A::div(stationary2, distance2));
    return wp::min(best, wp::max(lower, score));
}

} // namespace bvh
