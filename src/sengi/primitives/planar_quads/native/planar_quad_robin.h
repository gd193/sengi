#pragma once
#include "planar_quad_distance.h"

namespace bvh {

struct PlanarQuadRobinGeometry {
    template <class Geometry>
    CUDA_CALLABLE static inline PlanarQuad load(const Geometry &geometry, int slot) {
        return load_planar_quad(geometry, slot);
    }

    template <typename A, class Core>
    CUDA_CALLABLE static inline auto height(const wp::vec3 &p, const PlanarQuad &face, const Core &core, int slot) {
        return polygon_plane_height(A{}, p, face.a, face.b, face.c,
                                    [&] { return core.primitive_normal[slot]; });
    }

    template <typename A>
    CUDA_CALLABLE static inline auto farthest_score(const wp::vec3 &p, const PlanarQuad &face) {
        return polygon_farthest_score<A>(p, {face.a, face.b, face.c, face.d});
    }

    template <typename A>
    CUDA_CALLABLE static inline float closest_score(const wp::vec3 &p, const PlanarQuad &face) {
        return planar_quad_candidate<A>(p, face, INFINITY)[3];
    }
};

} // namespace bvh
