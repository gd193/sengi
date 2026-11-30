#pragma once
#include "triangle_nearest.h"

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

    template <class Core>
    CUDA_CALLABLE static inline wp::vec3 normal(const Core &core, int slot) {
        return core.primitive_normal.data[slot];
    }

    CUDA_CALLABLE static inline wp::vec2 vertex_distances(const wp::vec3 &p, const wp::vec3 &view,
                                                         const Face &face) {
        const float da2 = wp::dot(view, view);
        const float db2 = wp::dot(face.b - p, face.b - p);
        const float dc2 = wp::dot(face.c - p, face.c - p);
        return wp::vec2(wp::min(da2, wp::min(db2, dc2)), wp::max(da2, wp::max(db2, dc2)));
    }

    CUDA_CALLABLE static inline float farthest_score(const wp::vec3 &p, const Face &face) {
        const wp::vec3 da = face.a - p;
        const wp::vec3 db = face.b - p;
        const wp::vec3 dc = face.c - p;
        return wp::max(wp::dot(da, da), wp::max(wp::dot(db, db), wp::dot(dc, dc)));
    }

    CUDA_CALLABLE static inline float closest_score(const wp::vec3 &p, const Face &face) {
        return triangle_nearest_candidate(p, face.a, face.b, face.c, INFINITY)[3];
    }
};

} // namespace bvh
