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

    CUDA_CALLABLE static inline float closest_score(Fp32, const wp::vec3 &p, const PlanarQuad &face) {
        return planar_quad_candidate<Fp32>(p, face, INFINITY)[3];
    }

    CUDA_CALLABLE static inline FloatPair closest_score(Cfp32, const wp::vec3 &p, const PlanarQuad &face) {
        const auto lower = wp::min(wp::min(face.a, face.b), wp::min(face.c, face.d));
        const auto upper = wp::max(wp::max(face.a, face.b), wp::max(face.c, face.d));
        const auto point = bounded_planar_quad_projection<Cfp32>(p, face, lower, upper);
        return Cfp32::squared_distance(lift3<Fp32>(p), lift3<Fp32>(point));
    }
};

} // namespace bvh
