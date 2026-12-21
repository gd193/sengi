#pragma once
#include "../../../geometry/native/segment_distance.h"

namespace bvh {

template <typename A, typename V>
CUDA_CALLABLE inline float triangle_extent(PrecisionVec3<V> value) {
    return wp::max(wp::abs(round_vector<wp::vec3>(value)));
}

// Pick the outgoing edges around the shortest corner to reduce
// cancellation in the plane normal of a thin triangle.
template <typename A>
CUDA_CALLABLE inline wp::vec3 bounded_triangle_projection(wp::vec3 p, wp::vec3 a, wp::vec3 b, wp::vec3 c, const wp::vec3 &lower, const wp::vec3 &upper) {
    const auto q = lift3<A>(p);
    const auto av = lift3<A>(a), bv = lift3<A>(b), cv = lift3<A>(c);
    const auto ab = vector_sub<A>(bv, av), bc = vector_sub<A>(cv, bv), ca = vector_sub<A>(av, cv);
    const auto pa = vector_sub<A>(q, av);
    const auto bq = vector_sub<A>(bv, q), cq = vector_sub<A>(cv, q);
    // At a closest vertex both outgoing edges point away from the query.
    // Test their projections before constructing the face normal.
    const auto zero = A::from_float(0.f);
    const bool from_a_ab = A::less(zero, A::dot3(ab, pa));
    const bool from_a_ac = A::less(A::dot3(ca, pa), zero);
    const bool from_b_bc = A::less(A::dot3(bc, bq), zero);
    const bool from_b_ba = A::less(zero, A::dot3(ab, bq));
    const bool from_c_ca = A::less(A::dot3(ca, cq), zero);
    const bool from_c_cb = A::less(zero, A::dot3(bc, cq));

    const bool at_a = !from_a_ab && !from_a_ac;
    const bool at_b = !from_b_bc && !from_b_ba;
    const bool at_c = !from_c_ca && !from_c_cb;
    if (at_a || at_b || at_c)
        return at_a ? a : at_b ? b : c;

    // Only the three interval results are needed beyond this point.
    const bool inside_ab = from_a_ab && from_b_ba;
    const bool inside_bc = from_b_bc && from_c_cb;
    const bool inside_ca = from_c_ca && from_a_ac;
    const float extent_ab = triangle_extent<A>(ab), extent_bc = triangle_extent<A>(bc);
    const float extent_ca = triangle_extent<A>(ca);
    const float extent = wp::max(extent_ab, wp::max(extent_bc, extent_ca));
    const bool longest_ab = extent == extent_ab, longest_bc = extent == extent_bc;
    using Vector = decltype(vector_sub<A>(bv, av));
    const auto first = longest_ab ? Vector(bc) : longest_bc ? Vector(ca) : Vector(ab);
    const auto second = longest_ab ? Vector(ca) : longest_bc ? Vector(ab) : Vector(bc);
    const auto normal = A::cross3(first, second);
    const float normal_extent = triangle_extent<A>(normal);
    if (normal_extent == 0.f) {
        const auto d0 = A::dot3(ab, ab), d1 = A::dot3(bc, bc), d2 = A::dot3(ca, ca);
        // A collapsed triangle has the same hull as its longest edge.
        if (A::compare(d0, d1) >= 0 && A::compare(d0, d2) >= 0)
            return closest_segment<A>(p, a, b);
        return A::compare(d1, d2) >= 0 ? closest_segment<A>(p, b, c) : closest_segment<A>(p, c, a);
    }
    // An exterior edge with an interior line projection wins immediately.
    // Keep the signed sides for reconstruction if the face wins.
    const auto s0 = A::dot3(normal, A::cross3(ab, pa));
    const bool outer0 = A::less(s0, zero);
    if (outer0 && inside_ab)
        return closest_segment<A>(p, a, b);
    const auto pb = vector_sub<A>(q, bv);
    const auto s1 = A::dot3(normal, A::cross3(bc, pb));
    const bool outer1 = A::less(s1, zero);
    if (outer1 && inside_bc)
        return closest_segment<A>(p, b, c);
    const auto pc = vector_sub<A>(q, cv);
    const auto s2 = A::dot3(normal, A::cross3(ca, pc));
    const bool outer2 = A::less(s2, zero);
    if (outer2 && inside_ca)
        return closest_segment<A>(p, c, a);
    if (!(outer0 || outer1 || outer2)) {
        if (triangle_extent<A>(pa) > 4.f * extent) {
            // Barycentric reconstruction avoids subtracting two
            // large distances when the query lies far from the face.
            const auto sum = A::add(A::add(s0, s1), s2);
            if (A::less(zero, sum))
                return wp::min(wp::max(round_vector<wp::vec3>(vector_madd<A>(
                    A::div(s0, sum), vector_sub<A>(cv, av), vector_madd<A>(A::div(s2, sum), ab, av))), lower), upper);
        }
        const auto h = A::div(A::dot3(normal, pa), A::dot3(normal, normal));
        return wp::min(wp::max(round_vector<wp::vec3>(vector_madd<A>(A::neg(h), normal, q)), lower), upper);
    }

    const auto a2 = A::dot3(pa, pa), b2 = A::dot3(pb, pb), c2 = A::dot3(pc, pc);
    if (A::compare(a2, b2) <= 0 && A::compare(a2, c2) <= 0)
        return a;
    return A::compare(b2, c2) <= 0 ? b : c;
}

} // namespace bvh
