#pragma once
#include "ray_precision.h"

namespace bvh {

template <typename A, typename V>
CUDA_CALLABLE inline bool owns_projected_edge(PrecisionVec2<V> a, PrecisionVec2<V> b, bool positive) {
    const int dy = A::compare(b.y, a.y);
    const int order = dy != 0 ? dy : A::compare(a.x, b.x);
    return positive ? order > 0 : order < 0;
}

// A convex cyclic polygon intersects the projected origin when all edge
// determinants agree. Signs have the arithmetic policy's cross-product bounds.
template <typename A, typename V, unsigned N>
CUDA_CALLABLE inline bool projected_polygon_contains(const PrecisionVec2<V> (&corners)[N],
                                                      bool half_open) {
    int orientation = 0;
    bool owns_positive = true, owns_negative = true;
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const auto a = corners[i], b = corners[(i + 1) % N];
        const int side = A::sign(A::cross2(a, b));
        if (side != 0) {
            if (orientation != 0 && orientation != side)
                return false;
            orientation = side;
        } else if (half_open) {
            owns_positive &= owns_projected_edge<A>(a, b, true);
            owns_negative &= owns_projected_edge<A>(a, b, false);
        }
    }
    return orientation != 0 && (!half_open || (orientation > 0 ? owns_positive : owns_negative));
}

template <typename A, unsigned N, typename Ray>
CUDA_CALLABLE inline wp::vec2 polygon_crossing(const Ray &ray, const wp::vec3 (&v)[N],
                                               float minimum, float maximum,
                                               bool half_open, bool store_times) {
    using V = typename A::value_type;
    PrecisionVec2<V> corners[N];
    const auto origin = lift3<A>(ray.frame_origin);
    const auto sx = crossing_shear(A{}, ray.shear[0], ray.frame_direction[0], ray.frame_direction[2]);
    const auto sy = crossing_shear(A{}, ray.shear[1], ray.frame_direction[1], ray.frame_direction[2]);
    wp::vec3 lower = v[0], upper = v[0];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const auto offset = vector_sub<A>(ray_frame(lift3<A>(v[i]), ray.dominant_axis), origin);
        corners[i] = {A::madd(sx, offset.z, offset.x), A::madd(sy, offset.z, offset.y)};
        lower = wp::min(lower, v[i]);
        upper = wp::max(upper, v[i]);
    }
    if (!projected_polygon_contains<A>(corners, half_open))
        return wp::vec2(0.f);

    const auto first = lift3<A>(v[0]);
    const auto ab = vector_sub<A>(lift3<A>(v[1]), first);
    const auto ac = vector_sub<A>(lift3<A>(v[2]), first);
    const auto normal = A::cross3(ab, ac);
    const auto velocity = A::dot3(normal, lift3<A>(ray.direction));
    if (A::sign(velocity) == 0)
        return wp::vec2(0.f);
    const auto height = A::dot3(normal, vector_sub<A>(first, lift3<A>(ray.origin)));
    const float time = round_value<Round::nearest>(A::div(height, velocity));
    return clipped_ray_crossing<3>(ray, lower - ray.origin, upper - ray.origin, time, minimum, maximum, store_times);
}

template <typename A, unsigned N>
CUDA_CALLABLE inline int classify_planar_polygon(const wp::vec3 &point, const wp::vec3 (&v)[N]) {
    const auto first = lift3<A>(v[0]);
    const auto ab = vector_sub<A>(lift3<A>(v[1]), first);
    const auto ac = vector_sub<A>(lift3<A>(v[2]), first);
    const auto normal = A::cross3(ab, ac);
    const auto query = lift3<A>(point);
    // Plane and projected edge tests use their respective determinant and
    // cross-product bounds. On the plane use its dominant axis for contact.
    const int side = A::sign(A::dot3(normal, vector_sub<A>(first, query)));
    int axis = 0;
    if (side == 0) {
        const auto x = abs_value<A>(normal.x), y = abs_value<A>(normal.y), z = abs_value<A>(normal.z);
        axis = A::compare(x, y) >= 0 && A::compare(x, z) >= 0 ? 0 : A::compare(y, z) >= 0 ? 1 : 2;
    } else if (side != A::sign(normal.x)) {
        return 0;
    }
    using V = typename A::value_type;
    PrecisionVec2<V> corners[N];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const auto offset = ray_frame(vector_sub<A>(lift3<A>(v[i]), query), axis);
        corners[i] = {offset.x, offset.y};
    }
    return projected_polygon_contains<A>(corners, side != 0) ? (side == 0 ? 2 : 1) : 0;
}

} // namespace bvh
