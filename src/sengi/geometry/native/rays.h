#pragma once
#include "builtin.h"
#include "scalars.h"

namespace bvh {

// Expand each end separately to preserve closed slab eligibility after float32
// rounding. Use the same padded entry for ordering. If either endpoint
// overflows, keep the box eligible and order it at the query minimum.
CUDA_CALLABLE inline wp::vec2 ray_interval(float enter, float leave, float minimum) {
    const float magnitude = wp::max(wp::abs(enter), wp::abs(leave));
    const bool finite = wp::isfinite(magnitude);
    const float padding = 9.5367431640625e-7f * magnitude + 1.e-37f;
    const float padded_enter = enter - padding;
    return wp::vec2(finite ? padded_enter : minimum,
                    !finite || padded_enter <= leave + padding ? 1.f : 0.f);
}

template <int D, bool Divide>
CUDA_CALLABLE inline wp::vec3 ray_slabs(const wp::vec3 &origin, const wp::vec3 &components,
                                       const wp::vec3 &lower, const wp::vec3 &upper,
                                       float enter, float leave) {
    for (int axis = 0; axis < D; ++axis) {
        const float component = components[axis];
        if constexpr (Divide) {
            if (component == 0.f) {
                if (origin[axis] < lower[axis] || origin[axis] > upper[axis])
                    return wp::vec3(enter, leave, 0.f);
                continue;
            }
        }
        const float lo = lower[axis] - origin[axis];
        const float hi = upper[axis] - origin[axis];
        const float t0 = Divide ? lo / component : lo * component;
        const float t1 = Divide ? hi / component : hi * component;
        enter = wp::max(enter, wp::min(t0, t1));
        leave = wp::min(leave, wp::max(t0, t1));
    }
    return wp::vec3(enter, leave, 1.f);
}

template <int D>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 divide_ray_box(wp::vec3 origin, wp::vec3 direction, wp::vec3 lower,
                       wp::vec3 upper, float minimum, float maximum) {
    const auto slabs = ray_slabs<D, true>(origin, direction, lower, upper, minimum, maximum);
    return slabs[2] == 0.f ? wp::vec2(minimum, 0.f) : ray_interval(slabs[0], slabs[1], minimum);
}

template <int D, class Ray>
CUDA_CALLABLE inline float clamp_ray_time(const Ray &ray, const wp::vec3 &origin,
                                         const wp::vec3 &lower, const wp::vec3 &upper, float time) {
    const auto slabs = ray.fast
        ? ray_slabs<D, false>(origin, ray.inverse, lower, upper, -INFINITY, INFINITY)
        : ray_slabs<D, true>(origin, ray.direction, lower, upper, -INFINITY, INFINITY);
    // Expand each endpoint independently. Both maps are monotone in the
    // raw endpoint. Traversal has extra padding for overlap comparisons.
    constexpr float relative = 0x1p-21f;
    constexpr float absolute = 1.e-37f;
    const float enter = wp::isfinite(slabs[0])
        ? fmaf(-relative, wp::abs(slabs[0]), slabs[0]) - absolute : slabs[0];
    const float leave = wp::isfinite(slabs[1])
        ? fmaf(relative, wp::abs(slabs[1]), slabs[1]) + absolute : slabs[1];
    if (slabs[2] == 0.f || enter > leave || time != time)
        return quiet_nan();
    return wp::max(enter, wp::min(time, leave));
}

template <unsigned N>
CUDA_CALLABLE inline wp::vec2 ray_depth_terms(const wp::vec_t<N, float> &weights,
                                             const wp::vec_t<N, float> &depths, float direction) {
    float depth = weights[0] * depths[0], determinant = weights[0];
    for (unsigned i = 1; i < N; ++i) {
        depth = fmaf(weights[i], depths[i], depth);
        determinant += weights[i];
    }
    return wp::vec2(depth, determinant * direction);
}

template <unsigned N>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
float rescaled_ray_time(wp::vec_t<N, float> weights, wp::vec_t<N, float> depths, float direction) {
    float largest = 0.f;
    for (unsigned i = 0; i < N; ++i)
        largest = wp::max(largest, wp::abs(weights[i]));
    if (!wp::isfinite(largest))
        return quiet_nan();
    // Scale the largest weight below 1/4, so the sum of at most three
    // weighted terms stays finite. For a biased exponent E the required
    // factor is 2^(124-E). Encode the power directly, including subnormals.
    const int exponent = wp::min(0, 124 - int(float_bits(largest) >> 23));
    const uint32_t scale_bits = exponent >= -126
        ? uint32_t(exponent + 127) << 23 : 1u << (exponent + 149);
    weights = weights * float_from_bits(scale_bits);
    const auto terms = ray_depth_terms(weights, depths, direction);
    // A very small dominant component is possible on signed lines.
    // Divide in two steps to keep it out of the scaled product.
    if (wp::abs(direction) < 0x1p-122f) {
        float determinant = weights[0];
        for (unsigned i = 1; i < N; ++i)
            determinant += weights[i];
        return (terms[0] / determinant) / direction;
    }
    return terms[0] / terms[1];
}

template <unsigned N>
CUDA_CALLABLE inline float weighted_ray_time(const wp::vec_t<N, float> &weights,
                                             const wp::vec_t<N, float> &depths, float direction) {
    const auto terms = ray_depth_terms(weights, depths, direction);
    // A finite numerator divided by an overflowed denominator gives zero.
    // Preserve finite denominators and turn either infinity into NaN so
    // denominator overflow also reaches the final finiteness test.
    const float denominator = fmaf(0.f, terms[1], terms[1]);
    const float time = terms[0] / denominator;
    return wp::isfinite(time) ? time : rescaled_ray_time(weights, depths, direction);
}

template <unsigned D>
CUDA_CALLABLE inline bool valid_ray(const wp::vec_t<D, float> &origin,
                                    const wp::vec_t<D, float> &direction, float minimum,
                                    float maximum, int excluded, int count, bool line,
                                    bool exclusion) {

    for (unsigned axis = 0; axis < D; ++axis) {
        const float v = origin[axis];
        if (!(v == v && wp::abs(v) < 3.4028234e38f))
            return false;
    }
    bool nonzero = false;
    for (unsigned axis = 0; axis < D; ++axis) {
        const float v = direction[axis];
        if (!(v == v && wp::abs(v) < 3.4028234e38f))
            return false;
        nonzero |= v != 0.f;
    }
    if (!(minimum <= maximum) || minimum == INFINITY || maximum == -INFINITY)
        return false;
    if (exclusion && (excluded < -1 || excluded >= count))
        return false;
    return line ? nonzero : minimum >= 0.f && wp::dot(direction, direction) > 1.e-30f;
}

template <int D, class Ray>
CUDA_CALLABLE inline wp::vec2 ray_box(const Ray &ray, const wp::vec3 &lower,
                                     const wp::vec3 &upper, float minimum, float maximum) {
    // Tiny reciprocals can overflow and parallel slabs need containment tests.
    if (!ray.fast)
        return divide_ray_box<D>(ray.origin, ray.direction, lower, upper, minimum, maximum);

    const auto slabs = ray_slabs<D, false>(
        ray.origin, ray.inverse, lower, upper, minimum, maximum);
    return ray_interval(slabs[0], slabs[1], minimum);
}

template <class Ray>
CUDA_CALLABLE inline wp::vec3 first_ray_inverse(const Ray &ray) {
    if (ray.fast)
        return ray.inverse;
    wp::vec3 inverse;
    for (int axis = 0; axis < 3; ++axis) {
        const float d = ray.direction[axis];
        if (d != 0.f && wp::abs(d) < 1.e-20f)
            return wp::vec3(quiet_nan()); // Use the division-based slab test for tiny nonzero directions.
        inverse[axis] = d == 0.f ? INFINITY : 1.f / d;
    }
    return inverse;
}

template <class Ray>
CUDA_CALLABLE inline wp::vec2 first_ray_box(const Ray &ray, const wp::vec3 &inverse,
                                            const wp::vec3 &lower, const wp::vec3 &upper,
                                            float minimum, float maximum) {
    float enter = minimum, leave = maximum;
    for (int axis = 0; axis < 3; ++axis) {
        const float t0 = (lower[axis] - ray.origin[axis]) * inverse[axis];
        const float t1 = (upper[axis] - ray.origin[axis]) * inverse[axis];
        const bool positive = inverse[axis] > 0.f;
        // Float min/max ignore 0 * infinity on contact with a parallel slab.
        enter = wp::max(enter, positive ? t0 : t1);
        leave = wp::min(leave, positive ? t1 : t0);
    }
    if (wp::isfinite(enter) && leave > -INFINITY) {
        // First-hit rays have enter >= 0. For a near miss, enter >= leave;
        // bound both slab endpoints' rounding by 18 float epsilons on enter.
        // The unpadded value is used only to order children.
        constexpr float scale = 1.f - 18.f * 1.1920928955078125e-7f;
        return wp::vec2(enter, scale * enter - 2.1e-37f <= leave ? 1.f : 0.f);
    }
    for (int axis = 0; axis < 3; ++axis)
        if (ray.direction[axis] == 0.f &&
            (ray.origin[axis] < lower[axis] || ray.origin[axis] > upper[axis]))
            return wp::vec2(minimum, 0.f);
    return wp::vec2(minimum, 1.f);
}

} // namespace bvh
