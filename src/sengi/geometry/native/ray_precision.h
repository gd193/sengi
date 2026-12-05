#pragma once
#include "rays.h"
#include "../../util/native/compensated.h"

namespace bvh {

CUDA_CALLABLE inline float crossing_shear(Fp32, float shear, float, float) {
    return -shear;
}

CUDA_CALLABLE inline FloatPair crossing_shear(Cfp32, float, float transverse, float dominant) {
    return Cfp32::div(Cfp32::from_float(-transverse), dominant);
}

template <typename V>
CUDA_CALLABLE inline PrecisionVec3<V> ray_frame(PrecisionVec3<V> v, int axis) {
    // Let lanes with different dominant axes share one instruction sequence.
    return {axis == 0 ? v.y : axis == 1 ? v.z : v.x,
            axis == 0 ? v.z : axis == 1 ? v.x : v.y,
            axis == 0 ? v.x : axis == 1 ? v.y : v.z};
}

template <int D>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec3 crossing_slabs_with_parallel(wp::vec3 inverse, wp::vec3 lower, wp::vec3 upper) {
    // An infinite reciprocal represents a parallel component in the
    // supported range. Test containment before evaluating slab products.
    return ray_slabs<D, false, true>(wp::vec3(0.f), inverse, lower, upper, -INFINITY, INFINITY);
}

template <int D, class Ray>
CUDA_CALLABLE inline wp::vec2 clipped_ray_crossing(const Ray &ray, const wp::vec3 &lower,
                                                   const wp::vec3 &upper, float time, float minimum,
                                                   float maximum, bool store_times) {
    const auto slabs = ray.fast
        ? ray_slabs<D, false>(wp::vec3(0.f), ray.inverse, lower, upper, -INFINITY, INFINITY)
        : crossing_slabs_with_parallel<D>(ray.inverse, lower, upper);
    // Expand each finite endpoint independently. Both maps are monotone
    // and traversal pads the comparison across both rounded endpoints.
    constexpr float relative = 0x1p-21f;
    constexpr float absolute = 1.e-37f;
    const float enter = wp::isfinite(slabs[0])
        ? fmaf(-relative, wp::abs(slabs[0]), slabs[0]) - absolute : slabs[0];
    const float leave = wp::isfinite(slabs[1])
        ? fmaf(relative, wp::abs(slabs[1]), slabs[1]) + absolute : slabs[1];
    if (slabs[2] == 0.f || enter > leave || time != time)
        return wp::vec2(0.f);
    const float t = wp::max(enter, wp::min(time, leave));
    if (!(minimum <= t && t <= maximum))
        return wp::vec2(0.f);
    return wp::vec2(store_times ? t : 0.f, store_times && !wp::isfinite(t) ? -1.f : 1.f);
}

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
