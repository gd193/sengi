#pragma once
#include "rays.h"
#include "../../util/native/compensated.h"

namespace bvh {

template <typename V>
struct RayDepthTerms {
    V numerator, denominator;
};

template <typename A, typename V, unsigned N>
CUDA_CALLABLE inline RayDepthTerms<V> ray_depth_terms(const V (&weights)[N], const V (&depth)[N], V direction) {
    auto determinant = weights[0];
    auto numerator = A::mul(weights[0], depth[0]);
    #pragma unroll
    for (unsigned i = 1; i < N; ++i) {
        determinant = A::add(determinant, weights[i]);
        numerator = A::madd(weights[i], depth[i], numerator);
    }
    return {numerator, A::mul(determinant, direction)};
}

template <typename V, unsigned N>
struct RayDepthInput { V weights[N], depth[N]; };

template <typename A, typename V, unsigned N>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
float normalized_ray_time(RayDepthInput<V, N> input, float direction) {
    float weight_size = 0.f, depth_size = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        weight_size = wp::max(weight_size, wp::abs(round_value<Round::nearest>(input.weights[i])));
        depth_size = wp::max(depth_size, wp::abs(round_value<Round::nearest>(input.depth[i])));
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
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        input.weights[i] = A::mul(input.weights[i], weight_scale);
        input.depth[i] = A::mul(input.depth[i], depth_scale);
    }
    // Normalize the dominant direction separately from the depth so the
    // intermediate quotient stays in range under either arithmetic.
    const float d = wp::abs(direction);
    const auto direction_scale = A::from_float(d < 0x1p-30f || d > 0x1p30f ? normalizing_scale(d) : 1.0f);
    const auto scaled = ray_depth_terms<A>(input.weights, input.depth,
                                           A::mul(A::from_float(direction), direction_scale));
    const auto parameter = A::div(scaled.numerator, scaled.denominator);
    const auto time = A::mul(A::div(parameter, depth_scale), direction_scale);
    return round_value<Round::nearest>(time);
}

template <typename A, typename V, unsigned N>
CUDA_CALLABLE inline wp::vec2 weighted_ray_crossing(wp::vec2 window, float minimum, float maximum,
                                                     const V (&weights)[N], const V (&depth)[N],
                                                     float direction, bool store_times) {
    if (window[0] > window[1] || window[0] > maximum || window[1] < minimum)
        return wp::vec2(0.f);
    const auto terms = ray_depth_terms<A>(weights, depth, A::from_float(direction));
    const float num = wp::abs(round_value<Round::nearest>(terms.numerator));
    const float den = wp::abs(round_value<Round::nearest>(terms.denominator));
    // Inside this exponent range the quotient stays finite in both
    // policies. When the closed query interval contains the entire
    // padded slab window the exact value of a clamped time is irrelevant.
    if (!store_times && minimum <= window[0] && window[1] <= maximum &&
        num >= 0x1p-60f && num <= 0x1p60f && den >= 0x1p-60f && den <= 0x1p60f)
        return wp::vec2(0.f, 1.f);
    float time;
    // Both sums can be used directly if they are normal. Keep the
    // range normalization out of the hot interpolation body.
    if (num >= 0x1p-126f && den >= 0x1p-126f && wp::isfinite(num + den)) {
        time = round_value<Round::nearest>(A::div(terms.numerator, terms.denominator));
    } else {
        RayDepthInput<V, N> input;
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) {
            input.weights[i] = weights[i];
            input.depth[i] = depth[i];
        }
        time = normalized_ray_time<A>(input, direction);
    }
    return ray_crossing_in_window(window, time, minimum, maximum, store_times);
}

} // namespace bvh
