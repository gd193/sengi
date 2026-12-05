#pragma once
#include "../../../boundary/native/sampling.h"

namespace bvh {

template <typename A, typename Item>
CUDA_CALLABLE inline void sample_triangle(const Item &item, wp::vec2 uniforms,
                                          wp::vec3 &point, wp::vec3 &normal, float &pdf) {
    const auto a = lift3<A>(item.a), b = lift3<A>(item.b), c = lift3<A>(item.c);
    const auto area = triangle_area_vector<A>(a, b, c);
    const auto twice_area = A::sqrt(A::dot3(area, area));
    const auto candidate = sample_triangle_coordinates<A>(a, b, c, A::from_float(uniforms[0]),
                                                           A::from_float(uniforms[1]));
    store_surface_sample<A>(candidate, area, twice_area, point, normal, pdf);
}

} // namespace bvh
