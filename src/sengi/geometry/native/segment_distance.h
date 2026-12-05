#pragma once
#include "space.h"

namespace bvh {

template <typename A, typename Vector, typename V>
CUDA_CALLABLE inline Vector project_segment(Vector a, Vector b, Vector edge,
                                            V from_a, V from_b, V length2) {
    // Anchor at the nearer endpoint. The half-edge clamp leaves room for
    // rounded subtraction and reconstruction, keeping the point inside
    // the endpoint box even with an approximate quotient.
    const auto zero = A::from_float(0.0f);
    const bool start = !A::less(from_b, from_a);
    const auto denominator = A::less(zero, length2) ? length2 : A::from_float(1.0f);
    const auto fraction = A::div(A::min(from_a, from_b), denominator);
    const auto t = A::min(A::max(fraction, zero), A::from_float(0.5f));
    return start ? vector_madd<A>(t, edge, a) : vector_madd<A>(A::neg(t), edge, b);
}

template <typename A, typename Point>
CUDA_CALLABLE inline Point closest_segment(Point p, Point a, Point b) {
    using Space = decltype(point_operations(p));
    const auto pa = Space::template lift<A>(a), pb = Space::template lift<A>(b);
    const auto query = Space::template lift<A>(p);
    const auto edge = vector_sub<A>(pb, pa);
    return round_vector<Point>(project_segment<A>(pa, pb, edge,
        Space::template dot<A>(vector_sub<A>(query, pa), edge),
        Space::template dot<A>(vector_sub<A>(pb, query), edge),
        Space::template dot<A>(edge, edge)));
}

} // namespace bvh
