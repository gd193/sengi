#pragma once
#include "../../../geometry/native/polygon_crossing.h"
#include "../../../geometry/native/ray_precision.h"

namespace bvh {

template <typename A, typename V>
CUDA_CALLABLE inline PrecisionVec3<V> triangle_edge_weights(PrecisionVec2<V> a,
                                                            PrecisionVec2<V> b,
                                                            PrecisionVec2<V> c) {
    return {A::cross2(b, c), A::cross2(c, a), A::cross2(a, b)};
}

template <typename A, typename V>
CUDA_CALLABLE inline int triangle_projected_orientation(PrecisionVec3<V> w) {
    const auto zero = A::from_float(0.f);
    const auto smallest = min_value<A>(w.x, min_value<A>(w.y, w.z));
    const auto largest = max_value<A>(w.x, max_value<A>(w.y, w.z));
    const bool positive = A::less(zero, largest), negative = A::less(smallest, zero);
    if (positive && negative)
        return 2;
    return int(positive) - int(negative);
}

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
    const auto w = triangle_edge_weights<A>(x, y, z);
    const int orientation = triangle_projected_orientation<A>(w);
    if (orientation == 0 || orientation == 2)
        return wp::vec2(0.f);
    if (half_open && ((A::is_zero(w.x) && !owns_projected_edge<A>(y, z, orientation)) ||
                      (A::is_zero(w.y) && !owns_projected_edge<A>(z, x, orientation)) ||
                      (A::is_zero(w.z) && !owns_projected_edge<A>(x, y, orientation))))
        return wp::vec2(0.f);

    const auto lower = wp::min(a0, wp::min(b0, c0));
    const auto upper = wp::max(a0, wp::max(b0, c0));
    return weighted_ray_crossing<A>(primitive_ray_window<3>(ray, lower, upper), minimum, maximum,
                                    {w.x, w.y, w.z}, {a.z, b.z, c.z}, ray.frame_direction[2], store_times);
}

} // namespace bvh
