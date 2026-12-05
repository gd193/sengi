#pragma once
#include "rays.h"

namespace bvh {

template <typename A, typename V, unsigned N>
CUDA_CALLABLE inline float weighted_ray_time(const V (&weights)[N], const V (&depth)[N], float direction) {
    auto determinant = weights[0];
    auto numerator = A::mul(weights[0], depth[0]);
    #pragma unroll
    for (unsigned i = 1; i < N; ++i) {
        determinant = A::add(determinant, weights[i]);
        numerator = A::madd(weights[i], depth[i], numerator);
    }
    return round_value<Round::nearest>(A::div(numerator, A::mul(determinant, A::from_float(direction))));
}

} // namespace bvh
