#pragma once
#include "builtin.h"
#include "../../../util/native/compensated.h"

namespace bvh {

template <typename A, typename Item>
CUDA_CALLABLE inline void sample_segment(const Item &item, wp::vec2 uniforms,
                                          wp::vec2 &point, wp::vec2 &normal, float &pdf) {
    const auto a = lift2<A>(item.a), b = lift2<A>(item.b);
    const auto edge = vector_sub<A>(b, a);
    // Length uses the policy's dot and sqrt bounds. Normal and density
    // have one additional division and final rounding.
    const auto length = A::sqrt(A::dot2(edge, edge));
    point = round_vector<wp::vec2>(vector_madd<A>(A::from_float(uniforms[0]), edge, a));
    using V = typename A::value_type;
    normal = round_vector<wp::vec2>(PrecisionVec2<V>{A::div(edge.y, length), A::div(A::neg(edge.x), length)});
    pdf = round_value<Round::nearest>(A::div(A::from_float(1.0f), length));
}

} // namespace bvh
