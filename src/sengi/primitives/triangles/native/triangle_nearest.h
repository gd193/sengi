#pragma once
#include "triangle_distance.h"
#include "../../../geometry/native/box_distance.h"

namespace bvh {

template <typename A>
CUDA_CALLABLE inline wp::vec4 triangle_nearest_candidate(const wp::vec3 &query, const wp::vec3 &a,
                                                          const wp::vec3 &b, const wp::vec3 &c,
                                                          float limit) {
    const wp::vec3 lower = wp::min(a, wp::min(b, c)), upper = wp::max(a, wp::max(b, c));
    // Directed box arithmetic is a lower bound for every rounded point
    // clamped into this box. A closed cap keeps equality eligible.
    const float lower_score = conservative_box_score(query, lower, upper);
    if (lower_score > limit)
        return wp::vec4(0.f, 0.f, 0.f, -1.f);
    const wp::vec3 point = wp::min(wp::max(project_triangle<A>(query, a, b, c), lower), upper);
    const auto distance = A::squared_distance(lift3<Fp32>(query), lift3<Fp32>(point));
    const float score = wp::max(lower_score, round_value<Round::nearest>(distance));
    return wp::vec4(point[0], point[1], point[2], score);
}

template <typename A, typename Data>
CUDA_CALLABLE inline wp::vec4 triangle_nearest_at(const wp::vec3 &query, const Data &data,
                                                   int slot, float limit) {
    const wp::vec3 a = data.a[slot], b = data.b[slot], c = data.c[slot];
    return triangle_nearest_candidate<A>(query, a, b, c, limit);
}

} // namespace bvh
