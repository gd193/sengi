#pragma once
#include "builtin.h"
#include "../../util/native/compensated.h"

namespace bvh {

struct Space2PointOps {
    template <typename A>
    CUDA_CALLABLE static inline auto lift(wp::vec2 point) { return lift2<A>(point); }

    template <typename A, typename V>
    CUDA_CALLABLE static inline V dot(PrecisionVec2<V> a, PrecisionVec2<V> b) {
        return A::dot2(a, b);
    }

    template <typename A>
    CUDA_CALLABLE static inline auto distance2(wp::vec2 a, wp::vec2 b) {
        return A::squared_distance(lift<Fp32>(a), lift<Fp32>(b));
    }
};

struct Space3PointOps {
    template <typename A>
    CUDA_CALLABLE static inline auto lift(wp::vec3 point) { return lift3<A>(point); }

    template <typename A, typename V>
    CUDA_CALLABLE static inline V dot(PrecisionVec3<V> a, PrecisionVec3<V> b) {
        return A::dot3(a, b);
    }

    template <typename A>
    CUDA_CALLABLE static inline auto distance2(wp::vec3 a, wp::vec3 b) {
        // Match the directed box circuit's order (y, x, z). In FP32
        // monotonicity at each rounding point puts this score above the
        // directed box score. In CFP32, the <20u² relative error on a positive
        // sum of squares is below half the smallest adjacent output spacing.
        return A::squared_distance(
            PrecisionVec3<float>{a[1], a[0], a[2]}, PrecisionVec3<float>{b[1], b[0], b[2]});
    }
};

CUDA_CALLABLE inline Space2PointOps point_operations(wp::vec2) { return {}; }
CUDA_CALLABLE inline Space3PointOps point_operations(wp::vec3) { return {}; }

template <typename A, typename Point>
CUDA_CALLABLE inline auto point_distance2(Point a, Point b) {
    using Space = decltype(point_operations(a));
    return Space::template distance2<A>(a, b);
}

template <typename A, typename Point>
CUDA_CALLABLE inline float rounded_squared_distance(Point a, Point b) {
    return round_value<Round::nearest>(point_distance2<A>(a, b));
}

} // namespace bvh
