#pragma once
#include "builtin.h"

namespace bvh {

struct PlanarQuad {
    wp::vec3 a, b, c, d;
};

template <typename Geometry>
CUDA_CALLABLE inline PlanarQuad load_planar_quad(const Geometry &geometry, int slot) {
    return {geometry.a[slot], geometry.b[slot], geometry.c[slot], geometry.d[slot]};
}

} // namespace bvh
