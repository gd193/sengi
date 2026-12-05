#pragma once
#include "builtin.h"
#include "../../util/native/compensated.h"

namespace bvh {

// The square-root map is area preserving on the unit triangle. Each
// affine coordinate uses the policy's composition of scalar bounds.
template <typename A, typename V>
CUDA_CALLABLE inline PrecisionVec3<V> sample_triangle_coordinates(PrecisionVec3<V> a,
    PrecisionVec3<V> b, PrecisionVec3<V> c, V u, V v) {
    const auto root = A::sqrt(u);
    const auto one = A::from_float(1.0f);
    const auto first = A::div(A::sub(one, u), A::add(one, root));
    const auto second = A::mul(root, A::sub(one, v));
    const auto third = A::mul(root, v);
    return vector_madd<A>(third, c, vector_madd<A>(second, b, vector_scale<A>(a, first)));
}

template <typename A, typename V>
CUDA_CALLABLE inline auto triangle_area_vector(PrecisionVec3<V> a, PrecisionVec3<V> b, PrecisionVec3<V> c) {
    // Each area component inherits the cross-product bound on the
    // two edge differences. The squared norm is a positive dot.
    const auto ab = vector_sub<A>(b, a), bc = vector_sub<A>(c, b), ca = vector_sub<A>(a, c);
    const auto first = A::dot3(ab, ab), second = A::dot3(bc, bc), third = A::dot3(ca, ca);
    return A::compare(first, second) >= 0 && A::compare(first, third) >= 0 ? A::cross3(bc, ca)
         : A::compare(second, third) >= 0 ? A::cross3(ca, ab) : A::cross3(ab, bc);
}

template <typename A, typename V>
CUDA_CALLABLE inline void store_surface_sample(PrecisionVec3<V> candidate, PrecisionVec3<V> area,
    V twice_area, const wp::vec3 &lower, const wp::vec3 &upper,
    wp::vec3 &point, wp::vec3 &normal, float &pdf) {
    if (A::sign(twice_area) <= 0) {
        point = wp::vec3(0.f);
        normal = wp::vec3(0.f);
        pdf = 0.f;
        return;
    }
    // Clamp after rounding: the returned point belongs to the item AABB,
    // so the directed box score bounds its computed distance from below,
    // including when the same draw is queried again at a closed zero cap.
    point = wp::min(wp::max(round_vector<wp::vec3>(candidate), lower), upper);
    normal = round_vector<wp::vec3>(PrecisionVec3<V>{
        A::div(area.x, twice_area), A::div(area.y, twice_area), A::div(area.z, twice_area)});
    pdf = round_value<Round::nearest>(A::div(A::from_float(2.0f), twice_area));
}

} // namespace bvh
