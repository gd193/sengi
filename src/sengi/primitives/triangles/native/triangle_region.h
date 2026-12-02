#pragma once
#include "builtin.h"

namespace bvh {

CUDA_CALLABLE inline int region_support_decision(float low, float high, float radius, float margin) {
    const float lower_gap = low - radius;
    const float upper_gap = high + radius;
    if (lower_gap > margin || upper_gap < -margin)
        return 0;
    return lower_gap < -margin && upper_gap > margin ? 1 : -1;
}

// Requires a triangle whose three box coordinate intervals overlap.
// Returns 1 for intersection, 0 for separation, or -1 if undecided.
// M bounds the rounded displacements from lo, and E the rounded edges
// and plane diagonal. The exponent guard prevents overflow and leaves
// room for subnormal rounding error. The absolute support-gap bounds are
// 128*u*M*E for edge axes and 1024*u*M*E*E for the plane, with u = 2^-24.
CUDA_CALLABLE inline int triangle_region_filter(const wp::vec3 (&vertices)[3],
                                                 const wp::vec3 &lo, const wp::vec3 &hi) {
    const auto width = hi - lo;
    const auto diagonal = vertices[2] - vertices[0];
    wp::vec3 points[3], edges[3];
    float m = wp::max(wp::abs(width)), e = wp::max(wp::abs(diagonal));
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        points[i] = vertices[i] - lo;
        edges[i] = vertices[(i + 1) % 3] - vertices[i];
        m = wp::max(m, wp::max(wp::abs(points[i])));
        e = wp::max(e, wp::max(wp::abs(edges[i])));
    }
    if (!(m >= 0x1p-30f && m <= 0x1p30f && e >= 0x1p-30f && e <= 0x1p30f))
        return -1;

    const auto half = width * 0.5f;
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        points[i] = points[i] - half;

    const float edge_margin = (0x1p-17f * m) * e;
    #pragma unroll
    for (int edge = 0; edge < 3; ++edge) {
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            const int u = (axis + 1) % 3, v = (axis + 2) % 3;
            const float eu = edges[edge][u], ev = edges[edge][v];
            if (eu == 0.0f && ev == 0.0f)
                continue;
            const auto a = points[edge], c = points[(edge + 2) % 3];
            // Both edge endpoints have the same exact projection.
            const float anchor = eu * a[v] - ev * a[u];
            const float opposite = eu * c[v] - ev * c[u];
            const float low = wp::min(anchor, opposite);
            const float high = wp::max(anchor, opposite);
            const float radius = wp::abs(eu) * half[v] + wp::abs(ev) * half[u];
            const int decision = region_support_decision(low, high, radius, edge_margin);
            if (decision != 1)
                return decision;
        }
    }
    const auto normal = wp::cross(edges[0], diagonal);
    const float plane = wp::dot(normal, points[0]);
    const float plane_radius = wp::dot(wp::abs(normal), half);
    const float plane_margin = (0x1p-14f * m) * e * e;
    return region_support_decision(plane, plane, plane_radius, plane_margin);
}

} // namespace bvh
