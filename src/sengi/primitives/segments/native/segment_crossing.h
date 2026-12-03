#pragma once
#include "builtin.h"
#include "../../../geometry/native/rays.h"

namespace bvh {

template <typename Ray, typename Data>
CUDA_CALLABLE inline wp::vec2 segment_intersection(const Ray &ray, float minimum, float maximum,
                                                   const Data &data, int slot, bool half_open,
                                                   bool store_times) {
    const bool x_dominant = ray.dominant_axis == 0;
    const wp::vec2 origin(ray.origin[0], ray.origin[1]);
    const wp::vec2 a = data.a[slot] - origin, b = data.b[slot] - origin;
    const float za = x_dominant ? a[0] : a[1], zb = x_dominant ? b[0] : b[1];
    const float shear = x_dominant ? ray.shear[0] : ray.shear[1];
    const float sa = fmaf(-shear, za, x_dominant ? a[1] : a[0]);
    const float sb = fmaf(-shear, zb, x_dominant ? b[1] : b[0]);
    if (half_open) {
        if ((sa > 0.f) == (sb > 0.f))
            return wp::vec2(0.f);
    } else if (wp::min(sa, sb) > 0.f || wp::max(sa, sb) < 0.f || sa == sb) {
        return wp::vec2(0.f);
    }

    const float time = weighted_ray_time(wp::vec2(-sa, sb), wp::vec2(zb, za),
                                         ray.frame_direction[2]);
    // Subtraction is monotone, so the endpoint offsets also bound the
    // translated AABB. Reuse them for the slab calculation.
    const auto lo = wp::min(a, b), hi = wp::max(a, b);
    const float t = clamp_ray_time<2>(ray, wp::vec3(0.f), wp::vec3(lo[0], lo[1], 0.f),
                                     wp::vec3(hi[0], hi[1], 0.f), time);
    if (!(minimum <= t && t <= maximum))
        return wp::vec2(0.f);
    return wp::vec2(store_times ? t : 0.f, store_times && !wp::isfinite(t) ? -1.f : 1.f);
}

} // namespace bvh
