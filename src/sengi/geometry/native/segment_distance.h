#pragma once
#include "builtin.h"

namespace bvh {

template <typename Vec>
CUDA_CALLABLE inline Vec closest_segment(const Vec &p, const Vec &a, const Vec &b) {
    const auto ab = b - a;
    using Scalar = decltype(wp::dot(ab, ab));
    const Scalar from_a = wp::dot(p - a, ab);
    const Scalar from_b = wp::dot(b - p, ab);
    const Scalar length2 = wp::dot(ab, ab);

    // Use one division for either anchor. Measuring the offset from the
    // nearer endpoint preserves short displacements along long segments.
    const Scalar offset = wp::clamp(wp::min(from_a, from_b) / (length2 > Scalar(0) ? length2 : Scalar(1)), Scalar(0), Scalar(0.5));
    return from_a <= from_b ? a + offset * ab : b - offset * ab;
}

} // namespace bvh
