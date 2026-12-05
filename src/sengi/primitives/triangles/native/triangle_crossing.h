#pragma once
#include "../../../geometry/native/polygon_crossing.h"

namespace bvh {

template <typename A, typename V>
CUDA_CALLABLE inline PrecisionVec3<V> triangle_edge_weights(PrecisionVec2<V> a,
                                                            PrecisionVec2<V> b,
                                                            PrecisionVec2<V> c) {
    return {A::cross2(b, c), A::cross2(c, a), A::cross2(a, b)};
}

struct TriangleProjectedSides {
    bool positive, negative, boundary;
};

template <typename A, typename V>
CUDA_CALLABLE inline TriangleProjectedSides triangle_projected_sides(PrecisionVec3<V> w) {
    const auto zero = A::from_float(0.f);
    const auto smallest = A::min(w.x, A::min(w.y, w.z));
    const auto largest = A::max(w.x, A::max(w.y, w.z));
    return {A::less(zero, largest), A::less(smallest, zero),
            A::is_zero(smallest) || A::is_zero(largest)};
}

template <typename A, class Ray>
CUDA_CALLABLE inline wp::vec2 triangle_crossing(const Ray &ray, float minimum, float maximum,
                                               const wp::vec3 &a0, const wp::vec3 &b0, const wp::vec3 &c0,
                                               bool half_open, bool store_times) {
    const auto origin = lift3<A>(ray.origin);
    const auto sx = crossing_shear(A{}, ray.shear[0], ray.frame_direction[0], ray.frame_direction[2]);
    const auto sy = crossing_shear(A{}, ray.shear[1], ray.frame_direction[1], ray.frame_direction[2]);
    const auto project = [&](const wp::vec3 &p) {
        const auto offset = ray_frame(vector_sub<A>(lift3<A>(p), origin), ray.dominant_axis);
        using V = typename A::value_type;
        return PrecisionVec3<V>{A::madd(sx, offset.z, offset.x), A::madd(sy, offset.z, offset.y), offset.z};
    };
    const auto a = project(a0), b = project(b0), c = project(c0);
    using V = typename A::value_type;
    const PrecisionVec2<V> x{a.x, a.y}, y{b.x, b.y}, z{c.x, c.y};
    const auto w = triangle_edge_weights<A>(x, y, z);
    const auto sides = triangle_projected_sides<A>(w);
    if (sides.positive == sides.negative)
        return wp::vec2(0.f);
    if (half_open && sides.boundary &&
        ((A::is_zero(w.x) && !owns_projected_edge<A>(y, z, sides.positive)) ||
         (A::is_zero(w.y) && !owns_projected_edge<A>(z, x, sides.positive)) ||
         (A::is_zero(w.z) && !owns_projected_edge<A>(x, y, sides.positive))))
        return wp::vec2(0.f);

    const auto lower = wp::min(a0, wp::min(b0, c0));
    const auto upper = wp::max(a0, wp::max(b0, c0));
    const float time = weighted_ray_time<A>({w.x, w.y, w.z}, {a.z, b.z, c.z}, ray.frame_direction[2]);
    return clipped_ray_crossing<3>(ray, lower - ray.origin, upper - ray.origin, time, minimum, maximum, store_times);
}

} // namespace bvh
