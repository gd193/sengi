#pragma once
#include "../../../geometry/native/filtered_determinant.h"

namespace bvh {

struct PlanarQuad {
    wp::vec3 a, b, c, d;

    CUDA_CALLABLE wp::vec3 corner(int i) const {
        return i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
    }

    CUDA_CALLABLE CoordinateDifference edge(int i) const {
        return {corner((i + 1) % 4), corner(i)};
    }
};

template <class Geometry>
CUDA_CALLABLE PlanarQuad load_planar_quad(const Geometry &geometry, int slot) {
    return {geometry.a.data[slot], geometry.b.data[slot], geometry.c.data[slot],
            geometry.d.data[slot]};
}

} // namespace bvh
