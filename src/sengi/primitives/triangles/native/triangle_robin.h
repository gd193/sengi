#pragma once
#include "triangle_nearest.h"

#include "../../../geometry/native/polygon.h"
namespace bvh {

struct TriangleRobinGeometry {
    struct Face { wp::vec3 a, b, c; };

    template <class Geometry>
    CUDA_CALLABLE static inline Face load(const Geometry &geometry, int slot) {
        return {geometry.a[slot], geometry.b[slot], geometry.c[slot]};
    }

    CUDA_CALLABLE static inline wp::vec3 anchor(const Face &face) { return face.a; }

    template <class Core>
    CUDA_CALLABLE static inline wp::vec3 normal(const Core &core, int slot) {
        return core.primitive_normal[slot];
    }

    template <typename A>
    CUDA_CALLABLE static inline auto farthest_score(const wp::vec3 &p, const Face &face) {
        return polygon_farthest_score<A>(p, {face.a, face.b, face.c});
    }

    template <typename A>
    CUDA_CALLABLE static inline float closest_score(const wp::vec3 &p, const Face &face) {
        return triangle_nearest_candidate<A>(p, face.a, face.b, face.c, INFINITY)[3];
    }
};

} // namespace bvh
