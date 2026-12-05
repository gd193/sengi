#pragma once
#include "planar_quad.h"
#include "../../../geometry/native/polygon.h"

namespace bvh {

template <typename A>
CUDA_CALLABLE inline bool planar_quad_intersects(const PlanarQuad &face,
                                                  const wp::vec3 &lo, const wp::vec3 &hi) {
    return polygon_box_intersects<A>({face.a, face.b, face.c, face.d}, lo, hi);
}

} // namespace bvh
