#pragma once
#include "builtin.h"
#include "scalars.h"
#include "../../util/native/compensated.h"

namespace bvh {

// Expand each end separately to preserve closed slab eligibility after float32
// rounding. Use the same padded entry for ordering. If either endpoint
// overflows, keep the box eligible and order it at the query minimum.
CUDA_CALLABLE inline wp::vec2 ray_interval(float enter, float leave, float minimum) {
    const float magnitude = wp::max(wp::abs(enter), wp::abs(leave));
    const bool finite = wp::isfinite(magnitude);
    // Both endpoints can include subtraction and up to two ulps of
    // reciprocal or division error. Padding covers both rounded ends.
    const float padding = 0x1p-20f * magnitude + 1.e-37f;
    const float padded_enter = enter - padding;
    return wp::vec2(finite ? padded_enter : minimum,
                    !finite || padded_enter <= leave + padding ? 1.f : 0.f);
}

CUDA_CALLABLE inline wp::vec3 prepare_ray_inverse(const wp::vec3 &direction) {
    const auto inverse = [](float d) {
        return wp::abs(d) > 0x1p126f ? precision_detail::reciprocal_preserve_subnormal(d) : 1.f / d;
    };
    const wp::vec3 values(inverse(direction[0]), inverse(direction[1]), inverse(direction[2]));
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis)
        if (direction[axis] != 0.f && !wp::isfinite(values[axis]))
            return wp::vec3(quiet_nan());
    return values;
}

template <typename V>
CUDA_CALLABLE inline PrecisionVec3<V> ray_frame(PrecisionVec3<V> v, int axis) {
    if (axis == 0)
        return {v.y, v.z, v.x};
    if (axis == 1)
        return {v.z, v.x, v.y};
    return v;
}

template <int D, class Ray>
CUDA_CALLABLE inline wp::vec2 ray_shear(const Ray &ray) {
    const int axis = ray.dominant_axis;
    const float inverse = axis == 0 ? ray.inverse[0] : axis == 1 ? ray.inverse[1] : ray.inverse[2];
    const auto slope = [&](float numerator) {
        return wp::isnan(inverse) ? precision_detail::fdiv_rn(numerator, ray.dominant_direction)
                                  : precision_detail::multiply_preserve_subnormal(numerator, inverse);
    };
    if constexpr (D == 2) {
        // The planar frame stores its only transverse slope first.
        return wp::vec2(slope(axis == 0 ? ray.direction[1] : ray.direction[0]), 0.f);
    } else {
        const auto frame = ray_frame(lift3<Fp32>(ray.direction), axis);
        return wp::vec2(slope(frame.x), slope(frame.y));
    }
}

template <int D>
CUDA_CALLABLE inline wp::vec_t<D, float> ray_components(const wp::vec3 &v) {
    if constexpr (D == 2)
        return wp::vec2(v[0], v[1]);
    else
        return v;
}

template <int D, bool Divide>
CUDA_CALLABLE inline wp::vec3 ray_slabs(wp::vec_t<D, float> components,
                                       wp::vec_t<D, float> lower, wp::vec_t<D, float> upper,
                                       float enter, float leave) {
    for (int axis = 0; axis < D; ++axis) {
        const float component = components[axis];
        if constexpr (Divide) {
            if (component == 0.f) {
                if (lower[axis] > 0.f || upper[axis] < 0.f)
                    return wp::vec3(enter, leave, 0.f);
                continue;
            }
        }
        const float lo = lower[axis], hi = upper[axis];
        const float t0 = Divide ? Fp32::div(lo, component)
                                : precision_detail::multiply_preserve_subnormal(lo, component);
        const float t1 = Divide ? Fp32::div(hi, component)
                                : precision_detail::multiply_preserve_subnormal(hi, component);
        // A numeric comparison can treat a subnormal reciprocal as
        // zero under FTZ. Its stored sign still orders the endpoints.
        const bool forward = (float_bits(component) & 0x80000000u) == 0;
        // Keep slab endpoints ordered even when a parallel boundary
        // produces 0 * infinity. Min/max ignore that NaN.
        enter = wp::max(enter, forward ? t0 : t1);
        leave = wp::min(leave, forward ? t1 : t0);
    }
    return wp::vec3(enter, leave, 1.f);
}

template <int D>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec3 divide_ray_slabs(wp::vec_t<D, float> direction, wp::vec_t<D, float> lower,
                         wp::vec_t<D, float> upper, float minimum, float maximum) {
    return ray_slabs<D, true>(direction, lower, upper, minimum, maximum);
}

template <int D, class Ray>
CUDA_CALLABLE inline wp::vec3 prepared_ray_slabs(const Ray &ray, wp::vec_t<D, float> lower,
                                                   wp::vec_t<D, float> upper,
                                                   float minimum, float maximum) {
    if (!wp::isnan(ray.inverse[0])) {
        const auto slabs = ray_slabs<D, false>(ray_components<D>(ray.inverse), lower, upper, minimum, maximum);
        if (slabs[0] != INFINITY && slabs[1] != -INFINITY)
            return slabs;
        // An infinite endpoint can also arise from a parallel slab
        // outside the ray. The exceptional path checks containment.
    }
    return divide_ray_slabs<D>(ray_components<D>(ray.direction), lower, upper, minimum, maximum);
}

template <int D, class Ray>
CUDA_CALLABLE inline wp::vec2 clipped_ray_crossing(const Ray &ray, wp::vec_t<D, float> lower,
                                                   wp::vec_t<D, float> upper,
                                                   float time, float minimum, float maximum,
                                                   bool store_times) {
    // A parallel slab outside the ray produces an empty interval for
    // a finite crossing. Traversal has to distinguish that case from
    // endpoint overflow before it can prune a node.
    const auto slabs = wp::isnan(ray.inverse[0])
        ? divide_ray_slabs<D>(ray_components<D>(ray.direction), lower, upper, -INFINITY, INFINITY)
        : ray_slabs<D, false>(ray_components<D>(ray.inverse), lower, upper, -INFINITY, INFINITY);
    // Expand each endpoint independently. Both maps are monotone in the
    // raw endpoint and cover the approximate reciprocal and product.
    // Traversal pads the overlap comparison across both endpoints.
    constexpr float relative = 0x1p-21f;
    constexpr float absolute = 1.e-37f;
    const float enter = wp::isfinite(slabs[0])
        ? fmaf(-relative, wp::abs(slabs[0]), slabs[0]) - absolute : slabs[0];
    const float leave = wp::isfinite(slabs[1])
        ? fmaf(relative, wp::abs(slabs[1]), slabs[1]) + absolute : slabs[1];
    if (slabs[2] == 0.f || enter > leave || time != time)
        return wp::vec2(0.f);
    // The closed comparison uses the computed, clamped parameter. The
    // quotient error contributes to time accuracy, not the slab bound.
    const float t = wp::max(enter, wp::min(time, leave));
    if (!(minimum <= t && t <= maximum))
        return wp::vec2(0.f);
    return wp::vec2(store_times ? t : 0.f, store_times && !wp::isfinite(t) ? -1.f : 1.f);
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
    const auto slabs = prepared_ray_slabs<D>(ray, ray_components<D>(lower - ray.origin),
                                            ray_components<D>(upper - ray.origin), minimum, maximum);
    return slabs[2] == 0.f ? wp::vec2(minimum, 0.f) : ray_interval(slabs[0], slabs[1], minimum);
}

template <class Ray>
CUDA_CALLABLE inline wp::vec2 first_ray_box(const Ray &ray, const wp::vec3 &inverse,
                                            const wp::vec3 &lower, const wp::vec3 &upper,
                                            float minimum, float maximum) {
    const auto slabs = ray_slabs<3, false>(inverse, lower - ray.origin, upper - ray.origin, minimum, maximum);
    const float enter = slabs[0], leave = slabs[1];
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
