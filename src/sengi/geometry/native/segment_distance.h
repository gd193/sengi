#pragma once
#include "builtin.h"
#include "../../util/native/compensated.h"

namespace bvh {

template <typename A, unsigned D, typename V>
CUDA_CALLABLE inline wp::vec_t<D, float> project_segment(const wp::vec_t<D, float> &a, const wp::vec_t<D, float> &b,
                                                      V from_a, V from_b, V length2) {
    // Anchor at the nearer endpoint. Each offset and squared length uses
    // the policy dot bound, and the division inherits the scalar bound.
    const auto zero = A::from_float(0.0f);
    if (A::compare(from_a, zero) <= 0 || A::compare(length2, zero) <= 0)
        return a;
    if (A::compare(from_b, zero) <= 0)
        return b;
    const bool start = A::compare(from_a, from_b) <= 0;
    const auto t = min_value<A>(A::div(start ? from_a : from_b, length2), A::from_float(0.5f));
    if constexpr (D == 2) {
        const auto first = lift2<A>(start ? a : b), second = lift2<A>(start ? b : a);
        return round_vector<wp::vec_t<D, float>>(vector_madd<A>(t, vector_sub<A>(second, first), first));
    } else {
        const auto first = lift3<A>(start ? a : b), second = lift3<A>(start ? b : a);
        return round_vector<wp::vec_t<D, float>>(vector_madd<A>(t, vector_sub<A>(second, first), first));
    }
}

template <typename A, unsigned D>
CUDA_CALLABLE inline wp::vec_t<D, float> closest_segment(const wp::vec_t<D, float> &p,
                                                         const wp::vec_t<D, float> &a,
                                                         const wp::vec_t<D, float> &b) {
    if constexpr (D == 2) {
        const auto pa = lift2<A>(a), pb = lift2<A>(b), query = lift2<A>(p);
        const auto edge = vector_sub<A>(pb, pa);
        return project_segment<A>(a, b, A::dot2(vector_sub<A>(query, pa), edge),
                                  A::dot2(vector_sub<A>(pb, query), edge), A::dot2(edge, edge));
    } else {
        const auto pa = lift3<A>(a), pb = lift3<A>(b), query = lift3<A>(p);
        const auto edge = vector_sub<A>(pb, pa);
        return project_segment<A>(a, b, A::dot3(vector_sub<A>(query, pa), edge),
                                  A::dot3(vector_sub<A>(pb, query), edge), A::dot3(edge, edge));
    }
}

} // namespace bvh
