#pragma once
#include "../../../boundary/native/sampling.h"

namespace bvh {

template <typename A, typename Item>
CUDA_CALLABLE inline void sample_planar_quad(const Item &item, wp::vec2 uniforms,
                                              wp::vec3 &point, wp::vec3 &normal, float &pdf) {
    const auto a = lift3<A>(item.a), b = lift3<A>(item.b), c = lift3<A>(item.c), d = lift3<A>(item.d);
    const auto first = triangle_area_vector<A>(a, b, c), second = triangle_area_vector<A>(a, c, d);
    const auto length1 = A::sqrt(A::dot3(first, first)), length2 = A::sqrt(A::dot3(second, second));
    const auto total = A::add(length1, length2);
    const auto u = A::mul(A::from_float(uniforms[0]), total), v = A::from_float(uniforms[1]);
    const bool left = A::compare(u, length1) < 0 || A::sign(length2) == 0;
    const auto t = left ? A::div(u, length1) : A::div(A::sub(u, length1), length2);
    const auto unit = A::min(A::max(t, A::from_float(0.0f)), A::from_float(1.0f));
    const auto candidate = sample_triangle_coordinates<A>(a, left ? b : c, left ? c : d, unit, v);
    using V = typename A::value_type;
    const PrecisionVec3<V> area{A::add(first.x, second.x), A::add(first.y, second.y), A::add(first.z, second.z)};
    const auto lower = wp::min(wp::min(item.a, item.b), wp::min(item.c, item.d));
    const auto upper = wp::max(wp::max(item.a, item.b), wp::max(item.c, item.d));
    store_surface_sample<A>(candidate, area, total, lower, upper, point, normal, pdf);
}

} // namespace bvh
