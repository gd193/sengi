#pragma once
#include "planar_quad.h"

namespace bvh {

CUDA_CALLABLE inline int planar_quad_det_sign(const CoordinateDifference &a,
                                               const CoordinateDifference &b,
                                               const CoordinateDifference &c) {
    const auto estimate = estimate_det3(a.value<float>(), b.value<float>(), c.value<float>());
    const double value = estimate.certain() ? estimate.value : robust_det3(a, b, c);
    return (value > 0.0) - (value < 0.0);
}

CUDA_CALLABLE inline bool planar_quad_intersects(const PlanarQuad &face,
                                                  const wp::vec3 &lo, const wp::vec3 &hi) {
    const auto lower = wp::min(wp::min(face.a, face.b), wp::min(face.c, face.d));
    const auto upper = wp::max(wp::max(face.a, face.b), wp::max(face.c, face.d));
    if (lower[0] > hi[0] || lower[1] > hi[1] || lower[2] > hi[2] ||
        upper[0] < lo[0] || upper[1] < lo[1] || upper[2] < lo[2])
        return false;

    // The polygon plane is one SAT axis. Its support interval is a point.
    const auto ab = face.edge(0), bc = face.edge(1);
    const auto normal = planar_quad_normal<false>(face).value;
    wp::vec3 near, far;
    for (int i = 0; i < 3; ++i) {
        near[i] = normal[i] >= 0 ? lo[i] : hi[i];
        far[i] = normal[i] >= 0 ? hi[i] : lo[i];
    }
    if (planar_quad_det_sign(ab, bc, {near, face.a}) > 0 ||
        planar_quad_det_sign(ab, bc, {far, face.a}) < 0)
        return false;

    // Each external edge crossed with a box axis is a potential separator.
    for (int edge_index = 0; edge_index < 4; ++edge_index) {
        const auto edge = face.edge(edge_index);
        for (int axis = 0; axis < 3; ++axis) {
            const int u = (axis + 1) % 3, v = (axis + 2) % 3;
            if (edge.start[u] == edge.end[u] && edge.start[v] == edge.end[v])
                continue;
            const bool positive_u = edge.end[v] >= edge.start[v];
            const bool positive_v = edge.end[u] <= edge.start[u];
            near[u] = positive_u ? lo[u] : hi[u];
            far[u] = positive_u ? hi[u] : lo[u];
            near[v] = positive_v ? lo[v] : hi[v];
            far[v] = positive_v ? hi[v] : lo[v];
            const CoordinateDifference basis{axis_direction(axis), {}};
            const auto verts_ahead = [&](const wp::vec3 &corner, int sign) {
                for (int i = 0; i < 4; ++i) {
                    if (planar_quad_det_sign(edge, basis, {corner, face.corner(i)}) != sign)
                        return false;
                }
                return true;
            };
            if (verts_ahead(near, 1) || verts_ahead(far, -1))
                return false;
        }
    }
    return true;
}

} // namespace bvh
