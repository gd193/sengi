#pragma once
#include "filtered_determinant.h"

namespace bvh {

struct PlaneEdges {
    CoordinateDifference ab, bc;

    CUDA_CALLABLE CoordinateDifference edge(int i) const {
        return i == 0 ? ab : bc;
    }
};

CUDA_CALLABLE inline double refine_plane_height(wp::vec3 p, wp::vec3 a, wp::vec3 b, wp::vec3 c, double relative_error) {
    const CoordinateDifference ab{b, a}, bc{c, b};
    const double height_numerator = wide_det3<false>(ab, bc, {p, a}, relative_error).value;
    if (height_numerator == 0.0)
        return 0.0;
    return wp::abs(height_numerator) / wp::length(plane_normal<false>(PlaneEdges{ab, bc}, relative_error).value);
}

} // namespace bvh
