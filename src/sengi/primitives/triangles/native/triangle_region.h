#pragma once
#include "../../../geometry/native/polygon.h"

namespace bvh {

template <typename A>
CUDA_CALLABLE inline bool triangle_intersects(const wp::vec3 &a, const wp::vec3 &b, const wp::vec3 &c,
                                               const wp::vec3 &lo, const wp::vec3 &hi) {
    return polygon_box_intersects<A>({a, b, c}, lo, hi);
}

} // namespace bvh
