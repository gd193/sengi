#pragma once
#include "planar_quad.h"

namespace bvh {

template <typename T>
CUDA_CALLABLE int compare_plane_parameter(DeterminantEstimate<T> plane,
                                          DeterminantEstimate<T> velocity, T limit) {
    const T residual = fma(-limit, velocity.value, plane.value);
    const T relative_error = sizeof(T) == sizeof(float) ? T(0x1p-21) : T(0x1p-50);
    const T floor = sizeof(T) == sizeof(float) ? T(0x1p-120) : T(0);
    const T uncertainty = (plane.error + wp::abs(limit) * velocity.error) *
                          (T(1) + relative_error) + relative_error * wp::abs(residual) + floor;
    return wp::abs(residual) > uncertainty ? (residual > 0 ? 1 : -1) : 0;
}

CUDA_CALLABLE inline int plane_parameter_side(const CoordinateDifference &a,
                                               const CoordinateDifference &b,
                                               const CoordinateDifference &offset,
                                               const CoordinateDifference &direction,
                                               DeterminantEstimate<double> plane,
                                               DeterminantEstimate<double> velocity,
                                               double limit) {
    const int filtered = compare_plane_parameter(plane, velocity, limit);
    const int sign = filtered != 0 ? filtered : exact_plane_parameter(a, b, offset, direction, limit);
    return velocity.value > 0.0 ? sign : -sign;
}

// Each wide determinant has relative error at most 2^-40. The rounded
// binary64 quotient has relative error less than 2^-38.
template <typename Compare>
CUDA_CALLABLE float rounded_plane_parameter(double plane, double velocity, const Compare &compare) {
    const double time = plane / velocity;
    const double error = 0x1p-38 * wp::abs(time);
    const float lower = float(time - error), upper = float(time + error);
    if (lower != upper) {
        // The enclosure spans two adjacent binary32 results. Their midpoint
        // is exactly representable in binary64, including at overflow.
        constexpr double overflow = 0x1.ffffffp127;
        const double midpoint = lower == -INFINITY ? -overflow :
                                upper == INFINITY ? overflow :
                                0.5 * (double(lower) + double(upper));
        const int side = compare(midpoint);
        return side < 0 ? lower : side > 0 ? upper : float(midpoint);
    }
    return lower;
}

CUDA_CALLABLE inline bool planar_quad_contains_projection(
    const PlanarQuad &face, const wp::vec3 &origin, const CoordinateDifference &direction,
    bool positive, int axis, bool half_open) {
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        const auto edge = face.edge(i);
        const double value = robust_det3({edge.start, origin}, edge, direction);
        if (value != 0.0) {
            if ((value > 0.0) != positive)
                return false;
        } else if (half_open) {
            const int u = (axis + 1) % 3, v = (axis + 2) % 3;
            const double dx = -robust_det3(edge, direction, {axis_direction(v), {}});
            const double dy = robust_det3(edge, direction, {axis_direction(u), {}});
            // Both the orientation and shear coordinates carry the same
            // factor from the dominant direction, which cancels.
            if (!owns_edge(0.0, 0.0, dx, dy, positive ? 1.0 : -1.0))
                return false;
        }
    }
    return true;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
wp::vec2 refine_planar_quad_crossing(PlanarQuad face, wp::vec3 origin, wp::vec3 direction,
                                    int axis, float lo, float hi, bool half_open,
                                    bool store_times, bool verify_edges) {
    const auto ab = face.edge(0), bc = face.edge(1);
    const CoordinateDifference offset{face.a, origin}, dir{direction, {}};
    const auto velocity = wide_det3<false>(ab, bc, dir);
    if (velocity.value == 0.0)
        return wp::vec2(0.f);
    const bool positive = velocity.value > 0.0;
    if (verify_edges && !planar_quad_contains_projection(face, origin, dir, positive, axis, half_open))
        return wp::vec2(0.f);
    const auto plane = wide_det3<false>(ab, bc, offset);
    const auto compare = [&](double limit) {
        return plane_parameter_side(ab, bc, offset, dir, plane, velocity, limit);
    };
    if ((wp::isfinite(lo) && compare(lo) < 0) || (wp::isfinite(hi) && compare(hi) > 0))
        return wp::vec2(0.f);
    if (!store_times)
        return wp::vec2(0.f, 1.f);
    const float rounded = rounded_plane_parameter(plane.value, velocity.value, compare);
    return wp::isfinite(rounded) ? wp::vec2(rounded, 1.f) : wp::vec2(0.f, -1.f);
}

struct ProjectedCorner {
    wp::vec2 point, error;
};

CUDA_CALLABLE inline DeterminantEstimate<float> estimate_projected_edge(
    const ProjectedCorner &a, const ProjectedCorner &b) {
    const float x = a.point[0] * b.point[1], y = a.point[1] * b.point[0];
    const auto aa = wp::abs(a.point), bb = wp::abs(b.point);
    const float uncertainty = a.error[0] * (bb[1] + b.error[1]) +
                              a.error[1] * (bb[0] + b.error[0]) +
                              b.error[0] * aa[1] + b.error[1] * aa[0];
    return {x - y, 0x1p-20f * (wp::abs(x) + wp::abs(y)) +
                   1.000002f * uncertainty + 0x1p-120f};
}

template <class Ray>
CUDA_CALLABLE ProjectedCorner shear_planar_corner(const Ray &ray, const wp::vec3 &point) {
    const auto view = ray_frame_vertex(point, ray.dominant_axis) - ray.frame_origin;
    const wp::vec2 xy(view[0], view[1]);
    const wp::vec2 shift = ray.shear * view[2];
    return {xy - shift, (wp::abs(xy) + wp::abs(shift)) * 0x1p-20f + wp::vec2(0x1p-120f * (1.f + wp::abs(view[2])))};
}

CUDA_CALLABLE inline bool certify_planar_quad_time(
    const PlanarQuad &face, const wp::vec3 &origin, const wp::vec3 &direction,
    float plane_error, float velocity_error, float &rounded) {
    const auto b = wp::vec3d(face.b);
    const auto normal = wp::cross(b - wp::vec3d(face.a), wp::vec3d(face.c) - b);
    const double plane = wp::dot(normal, wp::vec3d(face.a) - wp::vec3d(origin));
    const double velocity = wp::dot(normal, wp::vec3d(direction));
    // The float32 permanent bounds also dominate binary64 rounding when
    // scaled by 2^-27, including the allowance for subnormal products.
    if (!(double(plane_error) * 0x1p-27 <= 0x1p-40 * wp::abs(plane) &&
          double(velocity_error) * 0x1p-27 <= 0x1p-40 * wp::abs(velocity)))
        return false;
    const double inverse = double(1.f / float(velocity));
    if (inverse == 0.0)
        return false;
    const double estimate = plane * inverse;
    const double time = fma(fma(-estimate, velocity, plane), inverse, estimate);
    const double error = 0x1p-38 * wp::abs(time);
    rounded = float(time);
    return float(time - error) == float(time + error);
}

template <class Ray>
CUDA_CALLABLE wp::vec2 planar_quad_crossing(const Ray &ray, const PlanarQuad &face,
                                           float lo, float hi, bool half_open, bool store_times) {
    const auto first = shear_planar_corner(ray, face.a);
    auto previous = first;
    bool positive = false, negative = false, uncertain = false;
    for (int i = 0; i < 4; ++i) {
        const auto next = i == 3 ? first : shear_planar_corner(ray, face.corner(i + 1));
        const auto side = estimate_projected_edge(previous, next);
        positive |= side.value > side.error && wp::isfinite(side.value);
        negative |= side.value < -side.error && wp::isfinite(side.value);
        uncertain |= !side.certain();
        if (positive && negative)
            return wp::vec2(0.f);
        previous = next;
    }
    if (!uncertain) {
        const auto ab = face.b - face.a, bc = face.c - face.b;
        const auto velocity = estimate_det3(ab, bc, ray.direction);
        if (velocity.certain()) {
            const bool forward = velocity.value > 0.f;
            const auto plane = estimate_det3(ab, bc, face.a - ray.origin);
            const bool finite_lo = wp::isfinite(lo), finite_hi = wp::isfinite(hi);
            const int near = finite_lo ? compare_plane_parameter(plane, velocity, lo) : 1;
            const int far = finite_hi ? compare_plane_parameter(plane, velocity, hi) : 1;
            if ((finite_lo && near != 0 && (near > 0) != forward) ||
                (finite_hi && far != 0 && (far > 0) == forward))
                return wp::vec2(0.f);
            if (near != 0 && far != 0) {
                if (!store_times)
                    return wp::vec2(0.f, 1.f);
                float time;
                if (certify_planar_quad_time(face, ray.origin, ray.direction,
                                             plane.error, velocity.error, time))
                    return wp::isfinite(time) ? wp::vec2(time, 1.f) : wp::vec2(0.f, -1.f);
            }
        }
    }
    return refine_planar_quad_crossing(face, ray.origin, ray.direction, ray.dominant_axis,
                                      lo, hi, half_open, store_times, uncertain);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
int refine_planar_quad_classification(PlanarQuad face, wp::vec3 point) {
    const CoordinateDifference ab = face.edge(0), bc = face.edge(1), offset{face.a, point};
    const wp::vec3 axis_x(1.f, 0.f, 0.f);
    const double distance = robust_det3(ab, bc, offset);
    if (distance == 0.0) {
        const auto n = plane_normal<false>(face).value;
        const auto m = wp::abs(n);
        const int axis = m[0] >= m[1] && m[0] >= m[2] ? 0 : m[1] >= m[2] ? 1 : 2;
        return planar_quad_contains_projection(face, point, {axis_direction(axis), {}},
                                               n[axis] > 0.0, axis, false) ? 2 : 0;
    }
    const CoordinateDifference direction{axis_x, {}};
    const double facing = robust_det3(ab, bc, direction);
    return facing != 0.0 && (facing > 0.0) == (distance > 0.0) &&
           planar_quad_contains_projection(face, point, direction, facing > 0.0, 0, true) ? 1 : 0;
}

template <class Core>
CUDA_CALLABLE int classify_planar_quad(const wp::vec3 &point, const Core &meta, int slot) {
    const int *ids = &meta.indices[4 * slot];
    const auto &vertices = meta.vertices;
    const PlanarQuad face{vertices[ids[0]], vertices[ids[1]], vertices[ids[2]], vertices[ids[3]]};
    const CoordinateDifference ab = face.edge(0), bc = face.edge(1), offset{face.a, point};
    const auto yz = [&](const wp::vec3 &corner) {
        return wp::vec2(corner[1] - point[1], corner[2] - point[2]);
    };
    const auto projected_side = [](const wp::vec2 &a, const wp::vec2 &b) {
        const float x = a[0] * b[1], y = a[1] * b[0];
        return DeterminantEstimate<float>{x - y, 0x1p-20f * (wp::abs(x) + wp::abs(y)) + 0x1p-120f};
    };
    const auto a = yz(face.a), b = yz(face.b), c = yz(face.c), d = yz(face.d);
    const auto e0 = projected_side(a, b), e1 = projected_side(b, c);
    const auto e2 = projected_side(c, d), e3 = projected_side(d, a);
    const auto pos = [](DeterminantEstimate<float> e) {
        return e.value > e.error;
    };
    const auto neg = [](DeterminantEstimate<float> e) {
        return e.value < -e.error;
    };
    const bool positive = pos(e0) || pos(e1) || pos(e2) || pos(e3);
    const bool negative = neg(e0) || neg(e1) || neg(e2) || neg(e3);
    if (positive && negative)
        return 0;
    const auto strict = [](DeterminantEstimate<float> e) { return wp::abs(e.value) > e.error; };
    if (strict(e0) && strict(e1) && strict(e2) && strict(e3)) {
        const auto plane = estimate_det3(ab.value<float>(), bc.value<float>(), offset.value<float>());
        if (plane.certain())
            return (plane.value > 0.f) == positive ? 1 : 0;
    }

    return refine_planar_quad_classification(face, point);
}

} // namespace bvh
