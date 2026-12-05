#pragma once
#include "builtin.h"
#include "../../util/native/compensated.h"

namespace bvh {

template <typename A, typename V>
CUDA_CALLABLE inline float view_angle(PrecisionVec3<V> view, PrecisionVec3<V> direction) {
    if (A::sign(A::dot3(view, view)) <= 0)
        return INFINITY;
    const auto normal = A::cross3(view, direction);
    return rounded_angle(A::sqrt(A::dot3(normal, normal)), A::dot3(view, direction));
}

template <typename A>
CUDA_CALLABLE inline float angular_bound(const wp::vec3 &query_origin, const wp::vec3 &query_direction,
                                         const wp::vec3 &lower, const wp::vec3 &upper) {
    const auto origin = lift3<A>(query_origin), direction = lift3<A>(query_direction);
    const auto half = A::from_float(0.5f);
    const auto lo = vector_sub<A>(lift3<A>(lower), origin), hi = vector_sub<A>(lift3<A>(upper), origin);
    const auto extent = vector_madd<A>(half, vector_sub<A>(hi, lo), lift3<A>(wp::vec3(0.f)));
    const auto view = vector_madd<A>(A::from_float(1.f), lo, extent);
    const auto length2 = A::dot3(view, view), radius2 = A::dot3(extent, extent);
    const auto d = round_value<Round::down>(length2), r = round_value<Round::up>(radius2);
    // Expand the circumscribed ball and deflate the center norm. The
    // extent/view differences followed by a dot cost at most 16u
    // relative to the endpoint magnitude squared. Using endpoint scale
    // also covers cancellation of the center offset.
    const auto corner2 = max_value<A>(A::dot3(lo, lo), A::dot3(hi, hi));
    const float error = upper_enclosure(A::mul(corner2, A::from_float(0x1p-19f)), 0.f);
    const float radius_up = upper_enclosure(r, error);
    const float distance_down = lower_enclosure(d, error);
    if (!(distance_down > radius_up) || !wp::isfinite(radius_up))
        return 0.f;
    const float cone = rounded_angle(Fp32::sqrt(radius_up),
                                    Fp32::sqrt(lower_enclosure(distance_down, radius_up)));
    // The inflated sphere covers rounding of the angle inputs. The
    // absolute margin covers atan2 and the final float32 subtraction.
    return wp::max(0.f, lower_enclosure(view_angle<A>(view, direction),
                                       add_up(cone, 0x1p-18f)));
}

template <typename A>
CUDA_CALLABLE inline wp::vec4 angular_segment(const wp::vec3 &query_origin, const wp::vec3 &query_direction,
                                               const wp::vec3 &a, const wp::vec3 &b) {
    const auto origin = lift3<A>(query_origin), direction = lift3<A>(query_direction);
    const auto first = lift3<A>(a), second = lift3<A>(b);
    const auto view = vector_sub<A>(first, origin), edge = vector_sub<A>(second, first);
    auto point = a;
    float score = view_angle<A>(view, direction);
    const float last = view_angle<A>(vector_sub<A>(second, origin), direction);
    if (last < score) {
        point = b;
        score = last;
    }
    const auto alpha = A::dot3(direction, view), beta = A::dot3(direction, edge);
    const auto c = A::dot3(view, view), d = A::dot3(view, edge), f = A::dot3(edge, edge);
    const auto denominator = A::diff_of_products(beta, d, alpha, f);
    if (A::sign(denominator) != 0) {
        const auto t = A::div(A::diff_of_products(alpha, d, beta, c), denominator);
        if (A::sign(t) > 0 && A::compare(t, A::from_float(1.f)) < 0) {
            const auto candidate = round_vector<wp::vec3>(vector_madd<A>(t, edge, first));
            const float other = view_angle<A>(vector_sub<A>(lift3<A>(candidate), origin), direction);
            if (other < score) {
                point = candidate;
                score = other;
            }
        }
    }
    return wp::vec4(point[0], point[1], point[2], score);
}

} // namespace bvh
