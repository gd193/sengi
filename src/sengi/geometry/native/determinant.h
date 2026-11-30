#pragma once
#include "builtin.h"

namespace bvh {

CUDA_CALLABLE inline double cross2(double ax, double ay, double bx, double by) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(__dmul_rn(ax, by), -__dmul_rn(ay, bx));
#else
    volatile double a = ax * by;
    volatile double b = ay * bx;
    return a - b;
#endif
}

CUDA_CALLABLE inline bool owns_edge(double ax, double ay, double bx, double by,
                                     double orientation) {
    const double dx = orientation * (bx - ax), dy = orientation * (by - ay);
    return dy > 0 || (dy == 0 && dx < 0);
}

// Project each vertex in the same cyclic coordinate order as the prepared ray.
CUDA_CALLABLE inline wp::vec3 ray_frame_vertex(const wp::vec3 &v, int dominant_axis) {
    if (dominant_axis == 0)
        return wp::vec3(v[1], v[2], v[0]);
    if (dominant_axis == 1)
        return wp::vec3(v[2], v[0], v[1]);
    return v;
}

} // namespace bvh
