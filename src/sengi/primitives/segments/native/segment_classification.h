#pragma once
#include "builtin.h"
#include "../../../util/native/compensated.h"

namespace bvh {

template <typename A, typename Meta>
CUDA_CALLABLE inline int classify_segment(const wp::vec2 &point, const Meta &meta, int slot) {
    const auto a = meta.vertices[meta.indices[2 * slot]];
    const auto b = meta.vertices[meta.indices[2 * slot + 1]];
    // orient2d inherits the policy's permanent-scaled error bound.
    const int side = A::sign(A::orient2d(lift2<Fp32>(point), lift2<Fp32>(a), lift2<Fp32>(b)));
    if (side == 0 && wp::min(a[0], b[0]) <= point[0] && point[0] <= wp::max(a[0], b[0]) &&
                     wp::min(a[1], b[1]) <= point[1] && point[1] <= wp::max(a[1], b[1]))
        return 2;
    if (a[1] <= point[1] && point[1] < b[1])
        return side > 0;
    if (b[1] <= point[1] && point[1] < a[1])
        return side < 0;
    return 0;
}

} // namespace bvh
