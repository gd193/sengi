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

    template <typename A, class Core>
    CUDA_CALLABLE static inline auto height(const wp::vec3 &p, const Face &face, const Core &core, int slot) {
        return polygon_plane_height(A{}, p, face.a, face.b, face.c,
                                    [&] { return core.primitive_normal[slot]; });
    }

    template <typename A>
    CUDA_CALLABLE static inline auto farthest_score(const wp::vec3 &p, const Face &face) {
        return polygon_farthest_score<A>(p, {face.a, face.b, face.c});
    }

    CUDA_CALLABLE static inline float closest_score(Fp32, const wp::vec3 &p, const Face &face) {
        return triangle_nearest_candidate<Fp32>(p, face.a, face.b, face.c, INFINITY)[3];
    }

    CUDA_CALLABLE static inline FloatPair closest_score(Cfp32, const wp::vec3 &p, const Face &face) {
        const auto lower = wp::min(face.a, wp::min(face.b, face.c));
        const auto upper = wp::max(face.a, wp::max(face.b, face.c));
        const auto point = bounded_triangle_projection<Cfp32>(p, face.a, face.b, face.c, lower, upper);
        return Cfp32::squared_distance(lift3<Fp32>(p), lift3<Fp32>(point));
    }
};

} // namespace bvh
