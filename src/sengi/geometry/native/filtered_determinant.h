#pragma once
#include "determinant.h"

namespace bvh {

CUDA_CALLABLE inline wp::vec3 axis_direction(int i) {
    return wp::vec3(float(i == 0), float(i == 1), float(i == 2));
}

struct CoordinateDifference {
    wp::vec3 end, start;

    template <typename T>
    CUDA_CALLABLE wp::vec_t<3, T> value() const {
        return wp::vec_t<3, T>(end) - wp::vec_t<3, T>(start);
    }
};

template <typename T>
struct DeterminantEstimate {
    T value, error;

    CUDA_CALLABLE bool certain() const {
        return wp::isfinite(value) && wp::abs(value) > error;
    }
};

// The six monomials each use three subtractions, two products and at most
// five subsequent sums. Allow margin for evaluating the absolute permanent.
template <typename T>
CUDA_CALLABLE DeterminantEstimate<T> estimate_det3(const wp::vec_t<3, T> &a,
                                                   const wp::vec_t<3, T> &b,
                                                   const wp::vec_t<3, T> &c) {
    const T x = a[1] * b[2], y = a[2] * b[0], z = a[0] * b[1];
    const T u = a[2] * b[1], v = a[0] * b[2], w = a[1] * b[0];
    const T value = (x - u) * c[0] + (y - v) * c[1] + (z - w) * c[2];
    const auto d = wp::abs(c);
    const T permanent = (wp::abs(x) + wp::abs(u)) * d[0] +
                        (wp::abs(y) + wp::abs(v)) * d[1] +
                        (wp::abs(z) + wp::abs(w)) * d[2];
    if constexpr (sizeof(T) == sizeof(float)) {
        // Absolute allowance for rounded subnormal products and sums.
        return {value, T(0x1p-19) * permanent + T(0x1p-120) *
                       (T(1) + d[0] + d[1] + d[2])};
    }
    return {value, T(0x1p-47) * permanent};
}

// Two rounded differences and a product per term, followed by one
// subtraction. Products and nonzero errors of binary32 inputs are normal
// in binary64, even when the binary32 coordinates are subnormal.
CUDA_CALLABLE inline DeterminantEstimate<double> estimate_det2(const wp::vec3d &a,
                                                               const wp::vec3d &b) {
    const double p = a[0] * b[1], q = a[1] * b[0];
    return {p - q, 0x1p-49 * (wp::abs(p) + wp::abs(q))};
}

template <bool Unroll>
struct DeterminantAccumulator {
    // CUDA treats an unroll count of zero as its usual heuristic.
    // Nonzero exact dyadic products are normal doubles. Their bits are
    // between -597 and 516, including float32 rounding midpoints. Keep
    // signed 64-bit bins with 32-bit radix; at most 384 terms are added
    // before carrying, so the bins cannot overflow.
    static constexpr int first_bit = -672;
    static constexpr int bins = 39;
    int64_t values[bins] = {};

    CUDA_CALLABLE void add(double value) {
        if (value == 0.0)
            return;
        uint64_t bits;
        memcpy(&bits, &value, sizeof(bits));
        const int sign = bits >> 63 ? -1 : 1;
        const uint64_t significand = (bits & 0xfffffffffffffull) | 0x10000000000000ull;
        const int offset = int((bits >> 52) & 0x7ff) - 1023 - 52 - first_bit;
        // Split the 53-bit significand once before shifting to the bin.
        const int index = offset / 32, shift = offset % 32;
        const uint64_t low = (significand & 0xffffffffull) << shift;
        const uint64_t high = ((significand >> 32) << shift) | (low >> 32);
        values[index] += sign * int64_t(low & 0xffffffffull);
        values[index + 1] += sign * int64_t(high & 0xffffffffull);
        values[index + 2] += sign * int64_t(high >> 32);
    }

    CUDA_CALLABLE void add_product(double a, double b) {
        const double high = a * b;
        add(fma(a, b, -high));
        add(high);
    }

    CUDA_CALLABLE void add_det2(const CoordinateDifference &a, const CoordinateDifference &b,
                                double scale) {
        for (int axis = 0; axis < 2; ++axis) {
            for (int mask = 0; mask < 4; ++mask) {
                const double x = mask & 1 ? -double(a.start[axis]) : double(a.end[axis]);
                const double y = mask & 2 ? -double(b.start[1 - axis]) : double(b.end[1 - axis]);
                const double product = axis == 0 ? x * y : -x * y;
                if (scale == 1.0)
                    add(product);
                else
                    add_product(product, scale);
            }
        }
    }

    CUDA_CALLABLE void add_det(const CoordinateDifference &a, const CoordinateDifference &b,
                               const CoordinateDifference &c, double scale) {
        #pragma unroll (Unroll ? 0 : 1)
        for (int term = 0; term < 6; ++term) {
            const int i = term % 3, j = (i + 1 + term / 3) % 3, k = 3 - i - j;
            #pragma unroll (Unroll ? 0 : 1)
            for (int mask = 0; mask < 8; ++mask) {
                const double x = mask & 1 ? -double(a.start[i]) : double(a.end[i]);
                const double y = mask & 2 ? -double(b.start[j]) : double(b.end[j]);
                const double z = mask & 4 ? -double(c.start[k]) : double(c.end[k]);
                if (x == 0.0 || y == 0.0 || z == 0.0)
                    continue;
                const double xy = x * y;  // Product of two binary32 values is exact.
                const double signed_z = term < 3 ? z : -z;
                const double high = xy * signed_z;
                const double low = fma(xy, signed_z, -high);
                if (scale == 1.0) {
                    add(low);
                    add(high);
                } else {
                    add_product(low, scale);
                    add_product(high, scale);
                }
            }
        }
    }

    CUDA_CALLABLE int sign() const {
        int64_t carry = 0;
        bool nonzero = false;
        #pragma unroll (Unroll ? 0 : 1)
        for (int i = 0; i < bins; ++i) {
            const int64_t value = values[i] + carry;
            nonzero |= uint32_t(value) != 0;
            carry = value >> 32;
        }
        return carry < 0 ? -1 : (nonzero || carry > 0 ? 1 : 0);
    }

    CUDA_CALLABLE double estimate() const {
        const int orientation = sign();
        int64_t carry = 0;
        double total = 0.0, scale = 0x1p-672;
        #pragma unroll (Unroll ? 0 : 1)
        for (int i = 0; i < bins; ++i) {
            const int64_t value = orientation * values[i] + carry;
            total += double(uint32_t(value)) * scale;
            scale *= 0x1p32;
            carry = value >> 32;
        }
        return orientation * total;
    }
};

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
double exact_det2(const CoordinateDifference &a, const CoordinateDifference &b) {
    DeterminantAccumulator<false> expansion;
    expansion.add_det2(a, b, 1.0);
    return expansion.estimate();
}

CUDA_CALLABLE inline DeterminantEstimate<double> wide_det2(const CoordinateDifference &a,
                                                          const CoordinateDifference &b) {
    auto result = estimate_det2(a.value<double>(), b.value<double>());
    if (result.error > 0x1p-40 * wp::abs(result.value)) {
        result.value = exact_det2(a, b);
        result.error = 0x1p-45 * wp::abs(result.value);
    }
    return result;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
int exact_line_parameter(const CoordinateDifference &offset, const CoordinateDifference &direction,
                         const CoordinateDifference &edge, double limit) {
    DeterminantAccumulator<false> expansion;
    expansion.add_det2(offset, edge, 1.0);
    if (limit != 0.0)
        expansion.add_det2(direction, edge, -limit);
    return expansion.sign();
}

template <bool Unroll>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
double exact_det3(const CoordinateDifference &a, const CoordinateDifference &b,
                  const CoordinateDifference &c) {
    DeterminantAccumulator<Unroll> expansion;
    expansion.add_det(a, b, c, 1.0);
    return expansion.estimate();
}

template <bool Unroll>
CUDA_CALLABLE inline DeterminantEstimate<double> wide_det3(const CoordinateDifference &a,
                                                          const CoordinateDifference &b,
                                                          const CoordinateDifference &c,
                                                          double relative_error = 0x1p-40) {
    auto result = estimate_det3(a.value<double>(), b.value<double>(), c.value<double>());
    if (result.error > relative_error * wp::abs(result.value)) {
        result.value = exact_det3<Unroll>(a, b, c);
        // The signed accumulator converts at most 39 nonnegative bins.
        result.error = 0x1p-45 * wp::abs(result.value);
    }
    return result;
}

CUDA_CALLABLE inline double robust_det3(const CoordinateDifference &a,
                                       const CoordinateDifference &b,
                                       const CoordinateDifference &c) {
    const auto estimate = estimate_det3(a.value<double>(), b.value<double>(), c.value<double>());
    // The all-zero permanent certifies structural zeros without refinement.
    return estimate.certain() || estimate.error == 0.0
        ? estimate.value : exact_det3<false>(a, b, c);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
int exact_plane_parameter(const CoordinateDifference &a, const CoordinateDifference &b,
                          const CoordinateDifference &offset, const CoordinateDifference &direction,
                          double limit) {
    DeterminantAccumulator<false> expansion;
    expansion.add_det(a, b, offset, 1.0);
    if (limit != 0.0)
        expansion.add_det(a, b, direction, -limit);
    return expansion.sign();
}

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

// A rounded binary32 reciprocal followed by one binary64 residual
// correction. The exponent guard keeps both binary32 operations normal.
// The seed relative error is below 2^-22, so the correction leaves
// relative error below 2^-43, including the binary64 arithmetic.
CUDA_CALLABLE inline double fast_plane_quotient(double numerator, double denominator) {
    const float d = float(denominator);
    if (!(wp::abs(d) >= 0x1p-120f && wp::abs(d) <= 0x1p120f))
        return NAN;
#if defined(__CUDA_ARCH__)
    const double inverse = __frcp_rn(d);
#else
    const double inverse = 1.f / d;
#endif
    const double t = numerator * inverse;
    return fma(fma(-t, denominator, numerator), inverse, t);
}

// Both determinants must have error below 2^-36 of their estimates.
// Enclose their quotient, the reciprocal refinement and both endpoint
// operations. An interval spanning a float32 midpoint needs refinement.
template <bool StoreTimes>
CUDA_CALLABLE bool filter_plane_event(double time, float lo, float hi, wp::vec2 &event) {
    if (!wp::isfinite(time))
        return false;
    const double error = 0x1p-34 * wp::abs(time);
    const double lower = time - error, upper = time + error;
    if (upper < lo || lower > hi) {
        event = wp::vec2(0.f);
        return true;
    }
    if (lower >= lo && upper <= hi) {
        if constexpr (!StoreTimes) {
            event = wp::vec2(0.f, 1.f);
            return true;
        }
        const float rounded = float(lower);
        if (rounded == float(upper)) {
            event = wp::vec2(rounded, wp::isfinite(rounded) ? 1.f : -1.f);
            return true;
        }
    }
    return false;
}

// Each wide determinant has relative error at most 2^-40. The rounded
// binary64 quotient has relative error less than 2^-38.
template <typename Compare>
CUDA_CALLABLE float rounded_plane_parameter(DeterminantEstimate<double> plane,
                                            DeterminantEstimate<double> velocity,
                                            const Compare &compare) {
    const double time = plane.value / velocity.value;
    const double error = 0x1p-38 * wp::abs(time);
    const float lower = float(time - error), upper = float(time + error);
    float rounded = float(time);
    if (lower != upper) {
        // The enclosure spans two adjacent binary32 results. Their midpoint
        // is exactly representable in binary64, including at overflow.
        constexpr double overflow = 0x1.ffffffp127;
        const double midpoint = lower == -INFINITY ? -overflow :
                                upper == INFINITY ? overflow :
                                0.5 * (double(lower) + double(upper));
        const int side = compare(midpoint);
        rounded = side < 0 ? lower : side > 0 ? upper : float(midpoint);
    }
    return rounded;
}

struct PlaneNormalEstimate {
    wp::vec3d value, error;
};

template <bool Unroll, class Face>
CUDA_CALLABLE inline PlaneNormalEstimate plane_normal(const Face &face, double relative_error = 0x1p-40) {
    const auto ab = face.edge(0), bc = face.edge(1);
    const auto x = wide_det3<Unroll>(ab, bc, {axis_direction(0), {}}, relative_error);
    const auto y = wide_det3<Unroll>(ab, bc, {axis_direction(1), {}}, relative_error);
    const auto z = wide_det3<Unroll>(ab, bc, {axis_direction(2), {}}, relative_error);
    return {{x.value, y.value, z.value}, {x.error, y.error, z.error}};
}

} // namespace bvh
