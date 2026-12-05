#pragma once
#include "builtin.h"
#include "segment_distance.h"

namespace bvh {

template <typename Normal>
CUDA_CALLABLE inline float polygon_plane_height(Fp32, const wp::vec3 &p,
    const wp::vec3 &a, const wp::vec3 &, const wp::vec3 &, Normal packed_normal) {
    const auto offset = vector_sub<Fp32>(lift3<Fp32>(p), lift3<Fp32>(a));
    return abs_value<Fp32>(Fp32::dot3(offset, lift3<Fp32>(packed_normal())));
}

template <typename Normal>
CUDA_CALLABLE inline FloatPair polygon_plane_height(Cfp32, const wp::vec3 &p,
    const wp::vec3 &a, const wp::vec3 &b, const wp::vec3 &c, Normal) {
    const auto anchor = lift3<Cfp32>(a);
    const auto ab = vector_sub<Cfp32>(lift3<Cfp32>(b), anchor);
    const auto ac = vector_sub<Cfp32>(lift3<Cfp32>(c), anchor);
    const auto offset = vector_sub<Cfp32>(lift3<Cfp32>(p), anchor);
    // The dot of the offset and the unnormalized normal is the plane
    // determinant. Exact differences keep packed-normal error out of it.
    const auto normal = Cfp32::cross3(ab, ac);
    const auto length2 = Cfp32::dot3(normal, normal);
    if (Cfp32::is_zero(length2))
        return Cfp32::from_float(0.0f);
    return Cfp32::div(abs_value<Cfp32>(Cfp32::dot3(offset, normal)), Cfp32::sqrt(length2));
}

// Orthogonal projection onto a convex planar polygon. If the projection
// exits an oriented half-space, the minimizer lies on the boundary.
// Cross and dot errors compose on their absolute monomial masses.
template <typename A, unsigned N>
CUDA_CALLABLE inline wp::vec3 project_polygon(const wp::vec3 &p, const wp::vec3 (&v)[N]) {
    const auto query = lift3<A>(p);
    const auto a = lift3<A>(v[0]), b = lift3<A>(v[1]), c = lift3<A>(v[2]);
    const auto ab = vector_sub<A>(b, a), bc = vector_sub<A>(c, b);
    const auto normal = A::cross3(ab, bc);
    const auto length2 = A::dot3(normal, normal);
    bool inside = A::sign(length2) > 0;
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const auto first = lift3<A>(v[i]), second = lift3<A>(v[(i + 1) % N]);
        const auto offset = vector_sub<A>(query, first);
        inside &= A::sign(A::dot3(A::cross3(vector_sub<A>(second, first), offset), normal)) >= 0;
    }
    if (inside) {
        const auto offset = vector_sub<A>(query, a);
        const auto time = A::div(A::dot3(offset, normal), length2);
        return round_vector<wp::vec3>(vector_madd<A>(A::neg(time), normal, query));
    }

    auto best = closest_segment<A>(p, v[0], v[1]);
    auto score = A::squared_distance(lift3<Fp32>(p), lift3<Fp32>(best));
    #pragma unroll
    for (unsigned i = 1; i < N; ++i) {
        const auto candidate = closest_segment<A>(p, v[i], v[(i + 1) % N]);
        const auto candidate_score = A::squared_distance(lift3<Fp32>(p), lift3<Fp32>(candidate));
        if (A::compare(candidate_score, score) < 0) {
            best = candidate;
            score = candidate_score;
        }
    }
    return best;
}

template <typename A, unsigned N>
CUDA_CALLABLE inline auto polygon_farthest_score(const wp::vec3 &p, const wp::vec3 (&v)[N]) {
    const auto query = lift3<Fp32>(p);
    auto score = A::squared_distance(query, lift3<Fp32>(v[0]));
    #pragma unroll
    for (unsigned i = 1; i < N; ++i)
        score = A::max(score, A::squared_distance(query, lift3<Fp32>(v[i])));
    return score;
}

template <typename V>
CUDA_CALLABLE inline V polygon_axis(PrecisionVec3<V> p, unsigned axis) {
    return axis == 0 ? p.x : axis == 1 ? p.y : p.z;
}

// Closed SAT. Each support difference uses the selected arithmetic,
// including signs near contact. Projection errors compose on monomial mass.
template <typename A, unsigned N>
CUDA_CALLABLE inline bool polygon_box_intersects(const wp::vec3 (&v)[N],
                                                 const wp::vec3 &lo, const wp::vec3 &hi) {
    auto lower = v[0], upper = v[0];
    #pragma unroll
    for (unsigned i = 1; i < N; ++i) {
        lower = wp::min(lower, v[i]);
        upper = wp::max(upper, v[i]);
    }
    if (lower[0] > hi[0] || lower[1] > hi[1] || lower[2] > hi[2] ||
        lo[0] > upper[0] || lo[1] > upper[1] || lo[2] > upper[2])
        return false;

    using V = typename A::value_type;
    const auto box_lo = lift3<A>(lo), box_hi = lift3<A>(hi);
    PrecisionVec3<V> vertices[N];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i)
        vertices[i] = lift3<A>(v[i]);
    const auto ab = vector_sub<A>(vertices[1], vertices[0]);
    const auto ac = vector_sub<A>(vertices[2], vertices[0]);
    const auto normal = A::cross3(ab, ac);
    const auto zero = A::from_float(0.0f);
    const auto plane_support = [&](bool high) {
        const PrecisionVec3<V> support{
            high == A::less(zero, normal.x) ? box_hi.x : box_lo.x,
            high == A::less(zero, normal.y) ? box_hi.y : box_lo.y,
            high == A::less(zero, normal.z) ? box_hi.z : box_lo.z,
        };
        return A::dot3(normal, vector_sub<A>(support, vertices[0]));
    };
    if (A::less(zero, plane_support(false)) || A::less(plane_support(true), zero))
        return false;

    // Translate projections to the edge start. Both edge endpoints
    // project to zero by construction. If the box support contains zero,
    // this axis cannot separate the shapes. Otherwise only the opposite
    // vertices can prove that the polygon reaches the box on this axis.
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const auto origin = vertices[i];
        const auto edge = vector_sub<A>(vertices[(i + 1) % N], origin);
        const auto lo_offset = vector_sub<A>(box_lo, origin);
        const auto hi_offset = vector_sub<A>(box_hi, origin);
        #pragma unroll
        for (unsigned axis = 0; axis < 3; ++axis) {
            const unsigned u = (axis + 1) % 3, w = (axis + 2) % 3;
            const auto x = polygon_axis(edge, u), y = polygon_axis(edge, w);
            const bool negative_x = A::less(x, zero), positive_y = A::less(zero, y);
            const auto minimum = A::diff_of_products(
                x, polygon_axis(negative_x ? hi_offset : lo_offset, w),
                y, polygon_axis(positive_y ? hi_offset : lo_offset, u));
            const auto maximum = A::diff_of_products(
                x, polygon_axis(negative_x ? lo_offset : hi_offset, w),
                y, polygon_axis(positive_y ? lo_offset : hi_offset, u));
            const bool above_zero = A::less(zero, minimum), below_zero = A::less(maximum, zero);
            if (!(above_zero || below_zero))
                continue;
            bool separated = true;
            #pragma unroll
            for (unsigned j = 2; j < N; ++j) {
                const auto point = vector_sub<A>(vertices[(i + j) % N], origin);
                const auto value = A::diff_of_products(x, polygon_axis(point, w), y, polygon_axis(point, u));
                separated &= above_zero ? A::less(value, minimum) : A::less(maximum, value);
            }
            if (separated)
                return false;
        }
    }
    return true;
}

} // namespace bvh
