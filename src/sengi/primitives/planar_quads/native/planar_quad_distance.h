#pragma once
#include "planar_quad.h"
#include "../../../geometry/native/box_distance.h"
#include "../../../geometry/native/polygon.h"

namespace bvh {

template <typename A>
CUDA_CALLABLE inline wp::vec3 project_planar_quad(const wp::vec3 &p, const PlanarQuad &face) {
    return project_polygon<A>(p, {face.a, face.b, face.c, face.d});
}

template <typename A>
CUDA_CALLABLE inline wp::vec3 bounded_planar_quad_projection(
    const wp::vec3 &p, const PlanarQuad &face, const wp::vec3 &lower, const wp::vec3 &upper) {
    return wp::min(wp::max(project_planar_quad<A>(p, face), lower), upper);
}

template <typename A>
CUDA_CALLABLE inline wp::vec4 planar_quad_candidate(const wp::vec3 &p, const PlanarQuad &face, float limit) {
    const auto lower = wp::min(wp::min(face.a, face.b), wp::min(face.c, face.d));
    const auto upper = wp::max(wp::max(face.a, face.b), wp::max(face.c, face.d));
    // The projected point is clamped into the input box. A directed box
    // lower bound is admissible and a closed cap retains equality.
    const float lower_score = conservative_box_score(p, lower, upper);
    if (lower_score > limit)
        return wp::vec4(0.f, 0.f, 0.f, -1.f);
    const auto point = bounded_planar_quad_projection<A>(p, face, lower, upper);
    const float score = wp::max(lower_score, rounded_squared_distance<A>(p, point));
    return wp::vec4(point[0], point[1], point[2], score);
}

} // namespace bvh
