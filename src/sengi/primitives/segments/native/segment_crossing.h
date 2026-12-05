#pragma once
#include "../../../geometry/native/ray_precision.h"

namespace bvh {

template <typename A, typename Ray, typename Data>
CUDA_CALLABLE inline wp::vec2 segment_intersection(const Ray &ray, float minimum, float maximum,
                                                   const Data &data, int slot, bool half_open,
                                                   bool store_times) {
    const bool x_dominant = ray.dominant_axis == 0;
    const auto origin = lift2<A>(ray.origin);
    const auto first = data.a[slot], second = data.b[slot];
    const auto a = vector_sub<A>(lift2<A>(first), origin), b = vector_sub<A>(lift2<A>(second), origin);
    const auto za = x_dominant ? a.x : a.y, zb = x_dominant ? b.x : b.y;
    const auto shear = crossing_shear(A{}, x_dominant ? ray.shear[0] : ray.shear[1],
        x_dominant ? ray.frame_direction[0] : ray.frame_direction[1], ray.frame_direction[2]);
    // Both endpoints use the same prepared slope and policy multiply-add.
    const auto sa = A::madd(shear, za, x_dominant ? a.y : a.x);
    const auto sb = A::madd(shear, zb, x_dominant ? b.y : b.x);
    const auto zero = A::from_float(0.f);
    const bool first_positive = A::less(zero, sa), second_positive = A::less(zero, sb);
    if (first_positive == second_positive &&
        (half_open || A::less(sa, zero) == A::less(sb, zero)))
        return wp::vec2(0.f);

    const float time = weighted_ray_time<A>({A::neg(sa), sb}, {zb, za}, ray.frame_direction[2]);
    const auto pa = round_vector<wp::vec2>(a), pb = round_vector<wp::vec2>(b);
    const auto lo = wp::min(pa, pb), hi = wp::max(pa, pb);
    // Subtraction is monotone. The already translated endpoints bound the
    // translated AABB and reuse the reciprocal prepared for traversal.
    return clipped_ray_crossing<2>(ray, wp::vec3(lo[0], lo[1], 0.f),
                                   wp::vec3(hi[0], hi[1], 0.f), time, minimum, maximum, store_times);
}

} // namespace bvh
