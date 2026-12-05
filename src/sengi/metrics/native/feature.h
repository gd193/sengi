#pragma once
#include "builtin.h"
#include "../../geometry/native/segment_distance.h"
#include "../../util/native/compensated.h"

namespace bvh {

template <typename A>
CUDA_CALLABLE inline bool feature_visible(wp::vec3 point, wp::vec3 anchor, wp::vec3 n0, wp::vec3 n1) {
    const auto view = vector_sub<A>(lift3<A>(point), lift3<A>(anchor));
    // Both normal sides inherit the selected dot error on the permanent.
    const auto first = A::dot3(view, lift3<A>(n0));
    const auto second = A::dot3(view, lift3<A>(n1));
    const auto zero = A::from_float(0.f);
    // The closed interval between the two side values must contain zero.
    return !A::less(zero, A::min(first, second)) && !A::less(A::max(first, second), zero);
}

template <typename A>
CUDA_CALLABLE inline float robin_feature_score(wp::vec3 point, wp::vec3 a, wp::vec3 b, wp::vec3 n0, wp::vec3 n1) {
    if (!feature_visible<A>(point, a, n0, n1))
        return INFINITY;
    return rounded_squared_distance<A>(point, closest_segment<A>(point, a, b));
}

} // namespace bvh
