#pragma once
#include "../../../geometry/native/polygon_crossing.h"
#include "../../../geometry/native/ray_precision.h"

namespace bvh {

template <typename A, class Ray>
CUDA_CALLABLE inline wp::vec2 triangle_crossing(const Ray &ray, float minimum, float maximum,
                                               const wp::vec3 &a0, const wp::vec3 &b0, const wp::vec3 &c0,
                                               bool half_open, bool store_times) {
    const auto origin = lift3<A>(ray.frame_origin);
    const auto sx = A::from_float(-ray.shear[0]), sy = A::from_float(-ray.shear[1]);
    const auto project = [&](const wp::vec3 &p) {
        const auto offset = vector_sub<A>(lift3<A>(ray_frame_vertex(p, ray.dominant_axis)), origin);
        using V = typename A::value_type;
        return PrecisionVec3<V>{A::madd(sx, offset.z, offset.x), A::madd(sy, offset.z, offset.y), offset.z};
    };
    const auto a = project(a0), b = project(b0), c = project(c0);
    using V = typename A::value_type;
    const PrecisionVec2<V> x{a.x, a.y}, y{b.x, b.y}, z{c.x, c.y};
    const V weights[]{A::cross2(y, z), A::cross2(z, x), A::cross2(x, y)};
    const int s0 = A::sign(weights[0]), s1 = A::sign(weights[1]), s2 = A::sign(weights[2]);
    const bool positive = s0 > 0 || s1 > 0 || s2 > 0;
    const bool negative = s0 < 0 || s1 < 0 || s2 < 0;
    if (positive == negative)
        return wp::vec2(0.f);
    const int orientation = positive ? 1 : -1;
    if (half_open && ((s0 == 0 && !owns_projected_edge<A>(y, z, orientation)) ||
                      (s1 == 0 && !owns_projected_edge<A>(z, x, orientation)) ||
                      (s2 == 0 && !owns_projected_edge<A>(x, y, orientation))))
        return wp::vec2(0.f);

    const float time = interpolated_ray_time<A>(weights, {a.z, b.z, c.z}, ray.frame_direction[2]);
    const auto lower = wp::min(a0, wp::min(b0, c0));
    const auto upper = wp::max(a0, wp::max(b0, c0));
    const float t = clamp_ray_time<3>(ray, ray.origin, lower, upper, time);
    if (!(minimum <= t && t <= maximum))
        return wp::vec2(0.f);
    return wp::vec2(store_times ? t : 0.f, store_times && !wp::isfinite(t) ? -1.f : 1.f);
}

} // namespace bvh
