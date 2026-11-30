#pragma once
#include "planar_quad_distance.h"
#include "../../../geometry/native/plane_height.h"

namespace bvh {

struct PlanarQuadRobinGeometry {
    template <class Geometry>
    CUDA_CALLABLE static PlanarQuad load(const Geometry &geometry, int slot) {
        return load_planar_quad(geometry, slot);
    }

    CUDA_CALLABLE static wp::vec3 anchor(const PlanarQuad &face) { return face.a; }

    CUDA_CALLABLE static double refine_height(const wp::vec3 &p, const PlanarQuad &face, double relative_error) {
        return refine_plane_height(p, face.a, face.b, face.c, relative_error);
    }

    template <class Core>
    CUDA_CALLABLE static wp::vec3 normal(const Core &core, int slot) {
        return core.primitive_normal.data[slot];
    }

    template <typename T>
    CUDA_CALLABLE static wp::vec_t<2, T> vertex_distances(
        const wp::vec_t<3, T> &p, const wp::vec_t<3, T> &view, const PlanarQuad &face) {
        const auto db = wp::vec_t<3, T>(face.b) - p;
        const auto dc = wp::vec_t<3, T>(face.c) - p;
        const auto dd = wp::vec_t<3, T>(face.d) - p;
        const T a = wp::dot(view, view), b = wp::dot(db, db), c = wp::dot(dc, dc), d = wp::dot(dd, dd);
        return {wp::min(wp::min(a, b), wp::min(c, d)), wp::max(wp::max(a, b), wp::max(c, d))};
    }

    template <typename T = float>
    CUDA_CALLABLE static T farthest_score(const wp::vec3 &p, const PlanarQuad &face) {
        const wp::vec_t<3, T> point(p);
        return vertex_distances(point, point - wp::vec_t<3, T>(face.a), face)[1];
    }

    CUDA_CALLABLE static float closest_score(const wp::vec3 &p, const PlanarQuad &face) {
        return planar_quad_candidate(p, face, INFINITY)[3];
    }
};

} // namespace bvh
