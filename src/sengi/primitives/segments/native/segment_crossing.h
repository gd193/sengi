#pragma once
#include "../../../geometry/native/ray_precision.h"

namespace bvh {

template <typename A, typename Ray, typename Data>
CUDA_CALLABLE inline wp::vec2 segment_intersection(const Ray &ray, float minimum, float maximum,
                                                   const Data &data, int slot, bool half_open,
                                                   bool store_times) {
    const bool x_dominant = ray.dominant_axis == 0;
    const auto origin = lift2<A>(ray.origin);
    const auto first = data.a[slot], second = data.b[slot];
    const auto a = vector_sub<A>(lift2<A>(first), origin), b = vector_sub<A>(lift2<A>(second), origin);
    const auto za = x_dominant ? a.x : a.y, zb = x_dominant ? b.x : b.y;
    const auto shear = A::from_float(-(x_dominant ? ray.shear[0] : ray.shear[1]));
    // Sheared edge signs use the policy multiply-add bound.
    const auto sa = A::madd(shear, za, x_dominant ? a.y : a.x);
    const auto sb = A::madd(shear, zb, x_dominant ? b.y : b.x);
    const int as = A::sign(sa), bs = A::sign(sb);
    if (half_open ? ((as > 0) == (bs > 0)) : (as == bs))
        return wp::vec2(0.f);

    using V = typename A::value_type;
    const V weights[]{A::neg(sa), sb};
    const float time = interpolated_ray_time<A>(weights, {zb, za}, ray.frame_direction[2]);
    const auto lo = wp::min(first, second), hi = wp::max(first, second);
    // Use the same outward padded slab interval as node traversal.
    const float t = clamp_ray_time<2>(ray, ray.origin, wp::vec3(lo[0], lo[1], 0.f),
                                     wp::vec3(hi[0], hi[1], 0.f), time);
    if (!(minimum <= t && t <= maximum))
        return wp::vec2(0.f);
    return wp::vec2(store_times ? t : 0.f, store_times && !wp::isfinite(t) ? -1.f : 1.f);
}

} // namespace bvh
