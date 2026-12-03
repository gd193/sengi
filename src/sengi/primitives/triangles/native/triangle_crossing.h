#pragma once
#include "../../../geometry/native/determinant.h"
#include "../../../geometry/native/rays.h"

namespace bvh {

// Called when the separately rounded products are equal. Their common
// rounded part cancels. Comparing the two FMA remainders gives the exact
// sign when they are representable; their difference also supplies the
// interpolation weight. If a remainder underflows, the edge can still
// round to zero. Reversing the edge always swaps the remainders.
CUDA_CALLABLE inline float projected_edge_remainder(float ax, float ay, float bx, float by) {
    const float product = ax * by;
    return fmaf(ax, by, -product) - fmaf(ay, bx, -product);
}

template <class Ray>
CUDA_CALLABLE inline wp::vec3 triangle_ray_vertex(const Ray &ray, const wp::vec3 &v) {
    auto p = ray_frame_vertex(v, ray.dominant_axis) - ray.frame_origin;
    p[0] = fmaf(-ray.shear[0], p[2], p[0]);
    p[1] = fmaf(-ray.shear[1], p[2], p[1]);
    return p;
}

template <class Ray>
CUDA_CALLABLE inline wp::vec2 triangle_crossing(const Ray &ray, float min_t, float max_t,
                                                const wp::vec3 &a0, const wp::vec3 &b0,
                                                const wp::vec3 &c0, bool half_open, bool store_times) {
    const auto a = triangle_ray_vertex(ray, a0);
    const auto b = triangle_ray_vertex(ray, b0);
    const auto c = triangle_ray_vertex(ray, c0);
    float u = cross2(b[0], b[1], c[0], c[1]);
    float v = cross2(c[0], c[1], a[0], a[1]);
    float w = cross2(a[0], a[1], b[0], b[1]);
    const float lower_edge = wp::min(u, wp::min(v, w));
    const float upper_edge = wp::max(u, wp::max(v, w));
    if (lower_edge < 0.f && upper_edge > 0.f)
        return wp::vec2(0.f);

    bool positive = upper_edge > 0.f;
    if (lower_edge == 0.f || upper_edge == 0.f) {
        if (u == 0.f)
            u = projected_edge_remainder(b[0], b[1], c[0], c[1]);
        if (v == 0.f)
            v = projected_edge_remainder(c[0], c[1], a[0], a[1]);
        if (w == 0.f)
            w = projected_edge_remainder(a[0], a[1], b[0], b[1]);
        positive = u > 0.f || v > 0.f || w > 0.f;
        const bool negative = u < 0.f || v < 0.f || w < 0.f;
        if (positive == negative)
            return wp::vec2(0.f);
    }

    // Without mixed signs, the determinant vanishes only if all three
    // edges are zero. Within the exact sign range that face spans no
    // sector at the ray. Its collapsed boundary traverses
    // each open part of the projected line twice in opposite directions.
    // In an unfolded fan the surviving faces adjoin the line on opposite
    // sides, so exactly one of their orientation-normalized edges is
    // top-left. At a vertex the top-left perturbation selects one sector.
    if (half_open) {
        const float orientation = positive ? 1.f : -1.f;
        if ((u == 0.f && !owns_edge(b[0], b[1], c[0], c[1], orientation)) ||
            (v == 0.f && !owns_edge(c[0], c[1], a[0], a[1], orientation)) ||
            (w == 0.f && !owns_edge(a[0], a[1], b[0], b[1], orientation)))
            return wp::vec2(0.f);
    }
    const float time = weighted_ray_time(wp::vec3(u, v, w), wp::vec3(a[2], b[2], c[2]),
                                         ray.frame_direction[2]);
    const auto lower = wp::min(a0, wp::min(b0, c0));
    const auto upper = wp::max(a0, wp::max(b0, c0));
    const float t = clamp_ray_time<3>(ray, ray.origin, lower, upper, time);
    if (!(min_t <= t && t <= max_t))
        return wp::vec2(0.f);
    return wp::vec2(store_times ? t : 0.f, store_times && !wp::isfinite(t) ? -1.f : 1.f);
}

} // namespace bvh
