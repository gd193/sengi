#pragma once
#include "builtin.h"
#include "rounding.h"

namespace bvh {

CUDA_CALLABLE inline float box_round_toward_zero(float value) {
    const uint32_t bits = triangle_vertex_bits(value);
    const uint32_t magnitude = bits & 0x7fffffffu;
    return magnitude != 0 && magnitude <= 0x7f800000u ? triangle_vertex_float(bits - 1) : value;
}

template <unsigned D>
CUDA_CALLABLE inline float conservative_box_score(const wp::vec_t<D, float> &query, const wp::vec3 &lower,
                                                  const wp::vec3 &upper) {
    static_assert(D == 2 || D == 3);
    const auto project = [](const wp::vec3 &box) {
        if constexpr (D == 2)
            return wp::vec2(box[0], box[1]);
        else
            return box;
    };
    const auto point = wp::min(wp::max(query, project(lower)), project(upper));
#if defined(__CUDA_ARCH__)
    const float x = __fsub_rz(query[0], point[0]);
    const float y = __fsub_rz(query[1], point[1]);
    const float z = D == 3 ? __fsub_rz(query[2], point[2]) : 0.0f;
    const float xy = D == 3 ? __fmaf_rd(x, x, __fmul_rd(y, y))
                               : __fmaf_rd(y, y, __fmul_rd(x, x));
    if constexpr (D == 3)
        return __fmaf_rd(z, z, xy);
    return xy;
#else
    // Step toward zero after each host operation so the result is a lower
    // bound under round-to-nearest without changing the rounding environment.
    const float x = box_round_toward_zero(query[0] - point[0]);
    const float y = box_round_toward_zero(query[1] - point[1]);
    const float xy = D == 3 ? box_round_toward_zero(fmaf(x, x, box_round_toward_zero(y * y)))
                            : box_round_toward_zero(fmaf(y, y, box_round_toward_zero(x * x)));
    if constexpr (D == 3) {
        const float z = box_round_toward_zero(query[2] - point[2]);
        return box_round_toward_zero(fmaf(z, z, xy));
    }
    return xy;
#endif
}

} // namespace bvh
