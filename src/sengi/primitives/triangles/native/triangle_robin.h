#pragma once
#include "triangle_nearest.h"
#include "../../../geometry/native/plane_height.h"

namespace bvh {

struct TriangleRobinGeometry {
    struct Face {
        wp::vec3 a, b, c;
    };

    template <class Geometry>
    CUDA_CALLABLE static inline Face load(const Geometry &geometry, int slot) {
        const wp::vec3 a = geometry.a.data[slot];
        const wp::vec3i ids = geometry.indices.data[slot];
        return {a, geometry.vertices.data[ids[1]], geometry.vertices.data[ids[2]]};
    }

    CUDA_CALLABLE static inline wp::vec3 anchor(const Face &face) { return face.a; }

    CUDA_CALLABLE static double refine_height(const wp::vec3 &p, const Face &face, double relative_error) {
        return refine_plane_height(p, face.a, face.b, face.c, relative_error);
    }

    template <class Core>
    CUDA_CALLABLE static inline wp::vec3 normal(const Core &core, int slot) {
        return core.primitive_normal.data[slot];
    }

    template <typename T>
    CUDA_CALLABLE static inline wp::vec_t<2, T> vertex_distances(
        const wp::vec_t<3, T> &p, const wp::vec_t<3, T> &view, const Face &face) {
        const auto db = wp::vec_t<3, T>(face.b) - p;
        const auto dc = wp::vec_t<3, T>(face.c) - p;
        const T a = wp::dot(view, view), b = wp::dot(db, db), c = wp::dot(dc, dc);
        return {wp::min(a, wp::min(b, c)), wp::max(a, wp::max(b, c))};
    }

    template <typename T = float>
    CUDA_CALLABLE static inline T farthest_score(const wp::vec3 &p, const Face &face) {
        const wp::vec_t<3, T> point(p);
        return vertex_distances(point, point - wp::vec_t<3, T>(face.a), face)[1];
    }

    CUDA_CALLABLE static inline float closest_score(const wp::vec3 &p, const Face &face) {
        return triangle_nearest_candidate(p, face.a, face.b, face.c, INFINITY)[3];
    }
};

} // namespace bvh
