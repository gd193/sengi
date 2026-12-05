#pragma once
#include "triangle_crossing.h"

namespace bvh {

template <typename A, typename V>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
int classify_parallel_triangle(PrecisionVec3<V> a, PrecisionVec3<V> b, PrecisionVec3<V> c) {
    const auto n = A::cross3(vector_sub<A>(b, a), vector_sub<A>(c, a));
    const bool project_y = A::less(abs_value<A>(n.z), abs_value<A>(n.y));
    const auto projected = [&](PrecisionVec3<V> p) {
        return project_y ? PrecisionVec2<V>{p.z, p.x} : PrecisionVec2<V>{p.x, p.y};
    };
    const auto w = triangle_edge_weights<A>(projected(a), projected(b), projected(c));
    const auto sides = triangle_projected_sides<A>(w);
    if (sides.positive == sides.negative)
        return 0;
    const auto depth = A::dot3(w, project_y ? PrecisionVec3<V>{a.y, b.y, c.y} : PrecisionVec3<V>{a.z, b.z, c.z});
    return A::is_zero(depth) ? 2 : 0;
}

template <typename A, class Meta>
CUDA_CALLABLE inline int classify_triangle(const wp::vec3 &point, const Meta &meta, int slot) {
    const int first = 3 * slot;
    const auto &vertices = meta.vertices;
    const auto a = vertices[meta.indices[first]];
    const auto b = vertices[meta.indices[first + 1]];
    const auto c = vertices[meta.indices[first + 2]];
    const auto q = lift3<A>(point);
    const auto pa = vector_sub<A>(lift3<A>(a), q);
    const auto pb = vector_sub<A>(lift3<A>(b), q);
    const auto pc = vector_sub<A>(lift3<A>(c), q);
    using V = typename A::value_type;
    const PrecisionVec2<V> x{pa.y, pa.z}, y{pb.y, pb.z}, z{pc.y, pc.z};
    const auto w = triangle_edge_weights<A>(x, y, z);
    const auto sides = triangle_projected_sides<A>(w);
    if (sides.positive && sides.negative)
        return 0;
    // A face parallel to the classification ray only contributes contact.
    if (!(sides.positive || sides.negative))
        return classify_parallel_triangle<A>(pa, pb, pc);
    // The determinant is a weighted depth sum over the projected edge
    // products. Its sign follows the policy bound on the permanent.
    const auto depth = A::dot3(w, {pa.x, pb.x, pc.x});
    if (A::is_zero(depth))
        return 2;
    if (A::less(A::from_float(0.0f), depth) != sides.positive)
        return 0;
    const int orientation = sides.positive ? 1 : -1;
    return (!A::is_zero(w.x) || owns_projected_edge<A>(y, z, orientation)) &&
           (!A::is_zero(w.y) || owns_projected_edge<A>(z, x, orientation)) &&
           (!A::is_zero(w.z) || owns_projected_edge<A>(x, y, orientation)) ? 1 : 0;
}

} // namespace bvh
