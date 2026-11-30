#pragma once
#include "filtered_determinant.h"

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

CUDA_CALLABLE inline wp::vec3 axis_direction(int i) {
    return wp::vec3(float(i == 0), float(i == 1), float(i == 2));
}

struct PlanarQuadNormal {
    wp::vec3d value, error;
};

template <bool Unroll>
CUDA_CALLABLE inline PlanarQuadNormal planar_quad_normal(const PlanarQuad &face) {
    const auto ab = face.edge(0), bc = face.edge(1);
    const auto x = wide_det3<Unroll>(ab, bc, {axis_direction(0), {}});
    const auto y = wide_det3<Unroll>(ab, bc, {axis_direction(1), {}});
    const auto z = wide_det3<Unroll>(ab, bc, {axis_direction(2), {}});
    return {{x.value, y.value, z.value}, {x.error, y.error, z.error}};
}

} // namespace bvh
