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
    using V = typename A::value_type;
    const auto qy = A::from_float(point[1]), qz = A::from_float(point[2]);
    const auto project = [&](const wp::vec3 &v) {
        return PrecisionVec2<V>{A::sub(A::from_float(v[1]), qy), A::sub(A::from_float(v[2]), qz)};
    };
    const auto x = project(a), y = project(b), z = project(c);
    const auto w = triangle_edge_weights<A>(x, y, z);
    const auto sides = triangle_projected_sides<A>(w);
    if (sides.positive && sides.negative)
        return 0;
    // Load depth only after the projected edge signs admit the point.
    const auto qx = A::from_float(point[0]);
    const auto da = A::sub(A::from_float(a[0]), qx);
    const auto db = A::sub(A::from_float(b[0]), qx);
    const auto dc = A::sub(A::from_float(c[0]), qx);
    // A face parallel to the classification ray only contributes contact.
    if (!(sides.positive || sides.negative))
        return classify_parallel_triangle<A, V>({da, x.x, x.y}, {db, y.x, y.y}, {dc, z.x, z.y});
    // The determinant is a weighted depth sum over the projected edge
    // products. Its sign follows the policy bound on the permanent.
    const auto depth = A::dot3(w, {da, db, dc});
    const int event = A::is_zero(depth) ? 2 : int(A::less(A::from_float(0.0f), depth) == sides.positive);
    if (sides.boundary && event == 1 &&
        ((A::is_zero(w.x) && !owns_projected_edge<A>(y, z, sides.positive)) ||
         (A::is_zero(w.y) && !owns_projected_edge<A>(z, x, sides.positive)) ||
         (A::is_zero(w.z) && !owns_projected_edge<A>(x, y, sides.positive))))
        return 0;
    return event;
}

} // namespace bvh
