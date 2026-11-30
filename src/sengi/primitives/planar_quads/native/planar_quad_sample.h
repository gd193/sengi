#pragma once
#include "planar_quad.h"

namespace bvh {

CUDA_CALLABLE inline double subtraction_tail(double x, double y, double difference) {
    const double virtual_y = x - difference;
    return (x - (difference + virtual_y)) + (virtual_y - y);
}

CUDA_CALLABLE inline PlaneNormalEstimate estimate_area_vector(const wp::vec3d &u, const wp::vec3d &v) {
    const auto x = estimate_det3(u, v, wp::vec3d(axis_direction(0)));
    const auto y = estimate_det3(u, v, wp::vec3d(axis_direction(1)));
    const auto z = estimate_det3(u, v, wp::vec3d(axis_direction(2)));
    return {{x.value, y.value, z.value}, {x.error, y.error, z.error}};
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec3d refine_planar_quad_area_vector(wp::vec3 a, wp::vec3 b, wp::vec3 c) {
    const wp::vec3d da(a), db(b), dc(c);
    const auto u = db - da, v = dc - db;
    const auto estimate = estimate_area_vector(u, v);
    auto normal = estimate.value;
    for (int i = 0; i < 3; ++i) {
        if (estimate.error[i] <= 0x1p-40 * wp::abs(normal[i]))
            continue;
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double xy = u[j] * v[k], yx = u[k] * v[j];
        // Zero residuals certify both products from the packed inputs.
        // Their difference then has only the final binary64 rounding.
        if (fma(u[j], v[k], -xy) == 0.0 && fma(u[k], v[j], -yx) == 0.0 &&
            subtraction_tail(db[j], da[j], u[j]) == 0.0 &&
            subtraction_tail(db[k], da[k], u[k]) == 0.0 &&
            subtraction_tail(dc[j], db[j], v[j]) == 0.0 &&
            subtraction_tail(dc[k], db[k], v[k]) == 0.0) {
            normal[i] = xy - yx;
        } else {
            normal[i] = exact_det3<false>({b, a}, {c, b}, {axis_direction(i), {}});
        }
    }
    return normal;
}

CUDA_CALLABLE inline wp::vec3d planar_quad_area_vector(wp::vec3 a, wp::vec3 b, wp::vec3 c) {
    const auto u = wp::vec3d(b) - wp::vec3d(a), v = wp::vec3d(c) - wp::vec3d(b);
    const auto estimate = estimate_area_vector(u, v);
    for (int i = 0; i < 3; ++i) {
        if (estimate.error[i] > 0x1p-40 * wp::abs(estimate.value[i]))
            return refine_planar_quad_area_vector(a, b, c);
    }
    return estimate.value;
}

} // namespace bvh
