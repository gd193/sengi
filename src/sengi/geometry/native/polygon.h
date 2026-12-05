#pragma once
#include "builtin.h"
#include "segment_distance.h"

namespace bvh {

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
        score = max_value<A>(score, A::squared_distance(query, lift3<Fp32>(v[i])));
    return score;
}

template <typename A>
CUDA_CALLABLE inline auto polygon_height(const wp::vec3 &p, const wp::vec3 &a,
                                          const wp::vec3 &b, const wp::vec3 &c) {
    const auto first = lift3<A>(a);
    const auto second = lift3<A>(b), third = lift3<A>(c);
    const auto ab = vector_sub<A>(second, first), bc = vector_sub<A>(third, second);
    const auto ca = vector_sub<A>(first, third);
    const auto ab2 = A::dot3(ab, ab), bc2 = A::dot3(bc, bc), ca2 = A::dot3(ca, ca);
    const auto normal = A::compare(ab2, bc2) >= 0 && A::compare(ab2, ca2) >= 0 ? A::cross3(bc, ca)
                      : A::compare(bc2, ca2) >= 0 ? A::cross3(ca, ab) : A::cross3(ab, bc);
    const auto norm2 = A::dot3(normal, normal);
    if (A::sign(norm2) <= 0)
        return A::from_float(0.0f);
    return A::div(abs_value<A>(A::dot3(normal, vector_sub<A>(lift3<A>(p), first))), A::sqrt(norm2));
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
    for (unsigned axis = 0; axis < 3; ++axis) {
        float lower = v[0][axis], upper = lower;
        for (unsigned i = 1; i < N; ++i) {
            lower = wp::min(lower, v[i][axis]);
            upper = wp::max(upper, v[i][axis]);
        }
        if (lower > hi[axis] || upper < lo[axis])
            return false;
    }

    const auto base = lift3<A>(lo);
    const auto width = vector_sub<A>(lift3<A>(hi), base);
    using V = typename A::value_type;
    PrecisionVec3<V> offsets[N];
    for (unsigned i = 0; i < N; ++i)
        offsets[i] = vector_sub<A>(lift3<A>(v[i]), base);
    const auto ab = vector_sub<A>(lift3<A>(v[1]), lift3<A>(v[0]));
    const auto ac = vector_sub<A>(lift3<A>(v[2]), lift3<A>(v[0]));
    const auto normal = A::cross3(ab, ac);
    const auto zero = A::from_float(0.0f);
    const auto support = [&](PrecisionVec3<V> n, bool upper) {
        return A::dot3(n, {upper == (A::sign(n.x) > 0) ? width.x : zero,
                           upper == (A::sign(n.y) > 0) ? width.y : zero,
                           upper == (A::sign(n.z) > 0) ? width.z : zero});
    };
    const auto plane = A::dot3(normal, offsets[0]);
    if (A::compare(plane, support(normal, false)) < 0 ||
        A::compare(plane, support(normal, true)) > 0)
        return false;
    for (unsigned i = 0; i < N; ++i) {
        const auto edge = vector_sub<A>(lift3<A>(v[(i + 1) % N]), lift3<A>(v[i]));
        for (unsigned axis = 0; axis < 3; ++axis) {
            const unsigned u = (axis + 1) % 3, w = (axis + 2) % 3;
            const auto x = polygon_axis(edge, u), y = polygon_axis(edge, w);
            const auto sign_x = A::sign(x), sign_y = A::sign(y);
            const auto lower = A::diff_of_products(x, sign_x < 0 ? polygon_axis(width, w) : zero,
                                                    y, sign_y > 0 ? polygon_axis(width, u) : zero);
            const auto upper = A::diff_of_products(x, sign_x > 0 ? polygon_axis(width, w) : zero,
                                                    y, sign_y < 0 ? polygon_axis(width, u) : zero);
            auto first = true, last = true;
            for (unsigned j = 0; j < N; ++j) {
                const auto point = offsets[j];
                const auto value = A::diff_of_products(x, polygon_axis(point, w), y, polygon_axis(point, u));
                first &= A::compare(value, lower) < 0;
                last &= A::compare(value, upper) > 0;
            }
            if (first || last)
                return false;
        }
    }
    return true;
}

} // namespace bvh
