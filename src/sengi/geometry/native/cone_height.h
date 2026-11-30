#pragma once
#include "builtin.h"

namespace bvh {

// Lower bound on the unsigned height of every element and a certificate that
// the same sign holds for both normals of every feature in the node.
CUDA_CALLABLE inline float cone_height(const wp::vec3 &relative_lower,
                                      const wp::vec3 &relative_upper,
                                      const wp::vec3 &extent,
                                      const wp::vec3 &axis,
                                      const wp::vec2 &angles, float radius) {
    // Both corner differences are taken before averaging. Their error is
    // bounded in the query frame by the center distance and box radius.
    const wp::vec3 view = 0.5f * (relative_lower + relative_upper);
    const float projection = wp::dot(axis, view);
    const float gap = wp::abs(projection) - wp::dot(wp::abs(axis), extent);
    if (!(gap > 0.0f))
        return 0.0f;
    const wp::vec3 perpendicular = view - projection * axis;
    const float slack = 4.0e-6f * (wp::length(view) + radius);
    return gap * angles[1] - angles[0] * (wp::length(perpendicular) + radius) - slack;
}

} // namespace bvh
