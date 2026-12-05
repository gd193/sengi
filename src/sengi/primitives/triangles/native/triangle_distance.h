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
CUDA_CALLABLE inline wp::vec3 project_triangle(const wp::vec3 &p, const wp::vec3 &a,
                                                const wp::vec3 &b, const wp::vec3 &c) {
    const auto q = lift3<A>(p);
    const auto av = lift3<A>(a), bv = lift3<A>(b), cv = lift3<A>(c);
    const auto ab = vector_sub<A>(bv, av), bc = vector_sub<A>(cv, bv), ca = vector_sub<A>(av, cv);
    const auto pa = vector_sub<A>(q, av), pb = vector_sub<A>(q, bv), pc = vector_sub<A>(q, cv);
    const float extent_ab = triangle_extent<A>(ab), extent_bc = triangle_extent<A>(bc);
    const float extent_ca = triangle_extent<A>(ca);
    const float extent = wp::max(extent_ab, wp::max(extent_bc, extent_ca));
    const auto scale = A::from_float(extent < 0x1p-22f || extent > 0x1p22f ? normalizing_scale(extent) : 1.0f);
    const auto e0 = vector_scale<A>(ab, scale), e1 = vector_scale<A>(bc, scale), e2 = vector_scale<A>(ca, scale);
    const auto n = extent == extent_ab ? A::cross3(e1, e2) :
                   extent == extent_bc ? A::cross3(e2, e0) : A::cross3(e0, e1);
    const float normal_extent = triangle_extent<A>(n);
    if (normal_extent == 0.f) {
        const auto d0 = A::dot3(e0, e0), d1 = A::dot3(e1, e1), d2 = A::dot3(e2, e2);
        // A collapsed triangle has the same hull as its longest edge.
        if (A::compare(d0, d1) >= 0 && A::compare(d0, d2) >= 0)
            return closest_segment<A>(p, a, b);
        return A::compare(d1, d2) >= 0 ? closest_segment<A>(p, b, c) : closest_segment<A>(p, c, a);
    }
    const auto normal = vector_scale<A>(n, A::from_float(
        normal_extent < 0x1p-22f || normal_extent > 0x1p22f ? normalizing_scale(normal_extent) : 1.0f));

    // The policy bounds the signed edge and plane projections on their
    // respective permanents. Retain the selected values for reconstruction.
    const auto s0 = A::dot3(normal, A::cross3(e0, pa));
    const auto s1 = A::dot3(normal, A::cross3(e1, pb));
    const auto s2 = A::dot3(normal, A::cross3(e2, pc));
    const bool outer0 = A::sign(s0) < 0, outer1 = A::sign(s1) < 0, outer2 = A::sign(s2) < 0;
    if (!(outer0 || outer1 || outer2)) {
        if (triangle_extent<A>(pa) > 4.f * extent) {
            // Barycentric reconstruction avoids subtracting two
            // large distances when the query lies far from the face.
            const auto sum = A::add(A::add(s0, s1), s2);
            if (A::sign(sum) > 0)
                return round_vector<wp::vec3>(vector_madd<A>(
                    A::div(s0, sum), vector_sub<A>(cv, av), vector_madd<A>(A::div(s2, sum), ab, av)));
        }
        const auto h = A::div(A::dot3(normal, pa), A::dot3(normal, normal));
        return round_vector<wp::vec3>(vector_madd<A>(A::neg(h), normal, q));
    }

    // Only an exterior edge with an interior line projection can contain
    // the minimizer. Otherwise the closest point is a vertex.
    if (outer0 && A::sign(A::dot3(e0, pa)) > 0 && A::sign(A::dot3(e0, pb)) < 0)
        return closest_segment<A>(p, a, b);
    if (outer1 && A::sign(A::dot3(e1, pb)) > 0 && A::sign(A::dot3(e1, pc)) < 0)
        return closest_segment<A>(p, b, c);
    if (outer2 && A::sign(A::dot3(e2, pc)) > 0 && A::sign(A::dot3(e2, pa)) < 0)
        return closest_segment<A>(p, c, a);
    const auto a2 = A::dot3(pa, pa), b2 = A::dot3(pb, pb), c2 = A::dot3(pc, pc);
    if (A::compare(a2, b2) <= 0 && A::compare(a2, c2) <= 0)
        return a;
    return A::compare(b2, c2) <= 0 ? b : c;
}

} // namespace bvh
