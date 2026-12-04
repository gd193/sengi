#pragma once

#include "eft.h"

#if defined(__CUDA_ARCH__)

namespace bvh {

enum class Round { nearest, down, up };

template <Round R>
__device__ __forceinline__ float round_value(float x) {
    return x;
}

// Correct rounding of the represented sum of a normalized pair. In range,
// RN has relative error <= u and directed rounding has error <= 2u.
template <Round R>
__device__ __forceinline__ float round_value(FloatPair x) {
    if constexpr (R == Round::nearest)
        return x.hi;
    if constexpr (R == Round::down)
        return __fadd_rd(x.hi, x.lo);
    if constexpr (R == Round::up)
        return __fadd_ru(x.hi, x.lo);
}

// Exact lift of either policy's represented value.
__device__ __forceinline__ FloatPair as_pair(float x) { return {x, 0.0f}; }
__device__ __forceinline__ FloatPair as_pair(FloatPair x) { return x; }

// Given a nonnegative upper bound on the absolute mathematical error,
// subtract/add it outward from a directed endpoint of the stored value.
template <typename Value>
__device__ __forceinline__ float lower_enclosure(Value x, float error) {
    return __fsub_rd(round_value<Round::down>(x), error);
}

template <typename Value>
__device__ __forceinline__ float upper_enclosure(Value x, float error) {
    return __fadd_ru(round_value<Round::up>(x), error);
}

// Convert a relative bound b < 1 on |stored - exact| / |exact| to
// an absolute upper bound via |exact| <= |stored| / (1 - b).
template <typename Value>
__device__ __forceinline__ float relative_error_enclosure(Value x, float bound) {
    const float magnitude = fmaxf(fabsf(round_value<Round::down>(x)),
                                  fabsf(round_value<Round::up>(x)));
    // Scale by the outward factor before multiplying so that flush-to-zero
    // cannot discard a subnormal numerator whose quotient would be normal.
    const float factor = __fdiv_ru(bound, __fsub_rd(1.0f, bound));
    return __fmul_ru(magnitude, factor);
}

namespace precision_detail {

// The sign and lexicographic comparison are exact by monotonicity of
// round-to-nearest and disjoint rounding cells for unequal heads.
__device__ __forceinline__ int compare(float a, float b) {
    return (a > b) - (a < b);
}

__device__ __forceinline__ int compare(FloatPair a, FloatPair b) {
    return a.hi == b.hi ? compare(a.lo, b.lo) : compare(a.hi, b.hi);
}

// DW error bounds apply to normalized pairs with finite, normal-range
// intermediate arithmetic and representable EFT residuals. Here u = 2^-24.
// References: Joldes, Muller and Popescu (JMP), doi:10.1145/3121432.

// Algorithm 4, Theorem 2.2: <= 2u^2 relative error.
__device__ __forceinline__ FloatPair add(FloatPair a, float b) {
    const auto sum = two_sum(a.hi, b);
    return fast_two_sum(sum.hi, __fadd_rn(sum.lo, a.lo));
}

// Algorithm 6, Theorem 3.1: < 3u^2 + 13u^3, even under cancellation.
__device__ __forceinline__ FloatPair add(FloatPair a, FloatPair b) {
    const auto high = two_sum(a.hi, b.hi);
    const auto low = two_sum(a.lo, b.lo);
    const auto joined = fast_two_sum(high.hi, __fadd_rn(high.lo, low.hi));
    return fast_two_sum(joined.hi, __fadd_rn(low.lo, joined.lo));
}

// Algorithm 9, Theorem 4.3: <= 2u^2 relative error.
__device__ __forceinline__ FloatPair mul(FloatPair a, float b) {
    const auto product = two_prod(a.hi, b);
    return fast_two_sum(product.hi, __fmaf_rn(a.lo, b, product.lo));
}

// JMP Algorithm 11. Muller and Rideau, Theorem 2.7
// (doi:10.1145/3484514): <= 5u^2/(1+u)^2 relative error.
__device__ __forceinline__ FloatPair mul(FloatPair a, FloatPair b) {
    const auto high = two_prod(a.hi, b.hi);
    const float cross = __fmul_rn(a.hi, b.lo);
    const float tail = __fmaf_rn(a.lo, b.hi, cross);
    return fast_two_sum(high.hi, __fadd_rn(high.lo, tail));
}

// Algorithm 15, Theorem 6.2: <= 3u^2 relative error. The first FMA
// residual is exact (JMP Property 6.1) when it is representable.
__device__ __forceinline__ FloatPair div(FloatPair a, float b) {
    const float head = __fdiv_rn(a.hi, b);
    const float residual = __fmaf_rn(-head, b, a.hi);
    const float tail = __fdiv_rn(__fadd_rn(residual, a.lo), b);
    return fast_two_sum(head, tail);
}

// Two-FMA residual correction. Let q=RN(a.hi/b.hi) and R=a-q*b.
// By JMP Property 6.1 (within range), the first FMA gives the exact
// a.hi-q*b.hi, with magnitude <= u*|a.hi|. Since |q*b.lo| <=
// u(1+u)*|a.hi|, |R| <= (3u+u^2)*|a.hi|. The second FMA errs by
// at most (2u^2+u^3)*|a.hi|. Adding a.lo leaves error < 6u^2*|a.hi|
// and a floating residual of magnitude < 4u*|a.hi|. Dividing by
// b.hi adds <= 4u^2*|a.hi/b.hi|, and replacing R/b by R/b.hi
// costs <= u*|R/a|*|a/b|. Since |a.hi/b.hi|/|a/b| <=
// (1+u)/(1-u), the total relative error is < 14u^2. The correction
// is smaller than q, so Fast2Sum preserves their represented sum.
// The divisor must be nonzero and the first FMA residual representable.
__device__ __forceinline__ FloatPair div(FloatPair a, FloatPair b) {
    const float head = __fdiv_rn(a.hi, b.hi);
    const float high = __fmaf_rn(-head, b.hi, a.hi);
    const float residual = __fmaf_rn(-head, b.lo, high);
    return fast_two_sum(head, __fdiv_rn(__fadd_rn(residual, a.lo), b.hi));
}

// Lefevre et al. (doi:10.1145/3568672), Algorithm 8 and Theorem 3.6:
// <= (25/8)u^2 relative error for positive x >= 2^-102. Zero is exact.
__device__ __forceinline__ FloatPair sqrt(FloatPair x) {
    if (x.hi == 0.0f)
        return x;
    const float head = __fsqrt_rn(x.hi);
    const float residual = __fmaf_rn(-head, head, x.hi);
    const float tail = __fdiv_rn(__fadd_rn(residual, x.lo), __fadd_rn(head, head));
    return fast_two_sum(head, tail);
}

}  // namespace precision_detail
}  // namespace bvh

#endif
