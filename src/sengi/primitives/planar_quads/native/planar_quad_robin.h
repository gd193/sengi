#pragma once
#include "planar_quad_distance.h"

namespace bvh {

struct PlanarQuadRobinGeometry {
    template <class Geometry>
    CUDA_CALLABLE static PlanarQuad load(const Geometry &geometry, int slot) {
        return load_planar_quad(geometry, slot);
    }

    CUDA_CALLABLE static wp::vec3 anchor(const PlanarQuad &face) { return face.a; }

    template <class Core>
    CUDA_CALLABLE static wp::vec3 normal(const Core &core, int slot) {
        return core.primitive_normal.data[slot];
    }

    CUDA_CALLABLE static wp::vec2 vertex_distances(
        const wp::vec3 &p, const wp::vec3 &view, const PlanarQuad &face) {
        const auto db = face.b - p, dc = face.c - p, dd = face.d - p;
        const float a = wp::dot(view, view), b = wp::dot(db, db), c = wp::dot(dc, dc), d = wp::dot(dd, dd);
        return {wp::min(wp::min(a, b), wp::min(c, d)), wp::max(wp::max(a, b), wp::max(c, d))};
    }

    CUDA_CALLABLE static float farthest_score(const wp::vec3 &p, const PlanarQuad &face) {
        return vertex_distances(p, p - face.a, face)[1];
    }

    CUDA_CALLABLE static float closest_score(const wp::vec3 &p, const PlanarQuad &face) {
        return planar_quad_candidate(p, face, INFINITY)[3];
    }
};

} // namespace bvh
