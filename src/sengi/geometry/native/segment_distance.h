#pragma once
#include "builtin.h"
#include "../../util/native/compensated.h"

namespace bvh {

template <typename A, typename Vector, typename V>
CUDA_CALLABLE inline Vector project_segment(Vector a, Vector b, Vector edge,
                                            V from_a, V from_b, V length2) {
    // Anchor at the nearer endpoint. Each offset and squared length uses
    // the policy dot bound, and the division inherits the scalar bound.
    const auto zero = A::from_float(0.0f);
    if (!A::less(zero, from_a) || !A::less(zero, length2))
        return a;
    if (!A::less(zero, from_b))
        return b;
    const bool start = !A::less(from_b, from_a);
    const auto t = min_value<A>(A::div(start ? from_a : from_b, length2), A::from_float(0.5f));
    return vector_madd<A>(start ? t : A::neg(t), edge, start ? Vector(a) : Vector(b));
}

template <typename A, unsigned D>
CUDA_CALLABLE inline wp::vec_t<D, float> closest_segment(wp::vec_t<D, float> p,
                                                         wp::vec_t<D, float> a,
                                                         wp::vec_t<D, float> b) {
    if constexpr (D == 2) {
        const auto pa = lift2<A>(a), pb = lift2<A>(b), query = lift2<A>(p);
        const auto edge = vector_sub<A>(pb, pa);
        return round_vector<wp::vec_t<D, float>>(project_segment<A>(pa, pb, edge,
            A::dot2(vector_sub<A>(query, pa), edge), A::dot2(vector_sub<A>(pb, query), edge), A::dot2(edge, edge)));
    } else {
        const auto pa = lift3<A>(a), pb = lift3<A>(b), query = lift3<A>(p);
        const auto edge = vector_sub<A>(pb, pa);
        return round_vector<wp::vec_t<D, float>>(project_segment<A>(pa, pb, edge,
            A::dot3(vector_sub<A>(query, pa), edge), A::dot3(vector_sub<A>(pb, query), edge), A::dot3(edge, edge)));
    }
}

} // namespace bvh
