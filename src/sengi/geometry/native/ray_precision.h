#pragma once
#include "rays.h"
#include "../../util/native/compensated.h"

namespace bvh {

template <typename A, typename V, unsigned N>
CUDA_CALLABLE inline float interpolated_ray_time(const V (&weights)[N], const V (&depth)[N], float direction) {
    float weight_size = 0.f, depth_size = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        weight_size = wp::max(weight_size, wp::abs(round_value<Round::nearest>(weights[i])));
        depth_size = wp::max(depth_size, wp::abs(round_value<Round::nearest>(depth[i])));
    }
    // Keep the largest weighted products below 2^124. Scaling each
    // factor only to the required binade preserves small cross terms.
    const auto product_scale = [](float magnitude) {
        if (magnitude > 0x1p60f)
            return normalizing_scale(magnitude) * 0x1p60f;
        if (magnitude < 0x1p-20f)
            return normalizing_scale(magnitude) * 0x1p-20f;
        return 1.0f;
    };
    const auto weight_scale = A::from_float(product_scale(weight_size));
    const auto depth_scale = A::from_float(product_scale(depth_size));
    auto determinant = A::mul(weights[0], weight_scale);
    auto numerator = A::mul(determinant, A::mul(depth[0], depth_scale));
    #pragma unroll
    for (unsigned i = 1; i < N; ++i) {
        const auto weight = A::mul(weights[i], weight_scale);
        determinant = A::add(determinant, weight);
        numerator = A::madd(weight, A::mul(depth[i], depth_scale), numerator);
    }
    // Normalize the dominant direction separately from the depth so the
    // intermediate quotient stays in range under either arithmetic.
    const float d = wp::abs(direction);
    const auto direction_scale = A::from_float(d < 0x1p-30f || d > 0x1p30f ? normalizing_scale(d) : 1.0f);
    const auto denominator = A::mul(determinant, A::mul(A::from_float(direction), direction_scale));
    const auto parameter = A::div(numerator, denominator);
    const auto time = A::mul(A::div(parameter, depth_scale), direction_scale);
    return round_value<Round::nearest>(time);
}

} // namespace bvh
