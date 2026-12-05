#pragma once
#include "triangle_crossing.h"

namespace bvh {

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
    const int orientation = triangle_projected_orientation<A>(w);
    if (orientation == 2)
        return 0;
    // A face parallel to the classification ray can still contain the
    // query. The general plane-contact test selects its projection axis.
    if (orientation == 0)
        return classify_planar_polygon<A>(point, {a, b, c});
    // The determinant is a weighted depth sum over the projected edge
    // products. Its sign follows the policy bound on the permanent.
    const auto depth = A::dot3(w, {pa.x, pb.x, pc.x});
    if (A::is_zero(depth))
        return 2;
    if (A::sign(depth) != orientation)
        return 0;
    return (!A::is_zero(w.x) || owns_projected_edge<A>(y, z, orientation)) &&
           (!A::is_zero(w.y) || owns_projected_edge<A>(z, x, orientation)) &&
           (!A::is_zero(w.z) || owns_projected_edge<A>(x, y, orientation)) ? 1 : 0;
}

} // namespace bvh
