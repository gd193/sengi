#pragma once

#include "eft.h"

namespace bvh {

namespace precision_detail {

#if !defined(__CUDACC__)
SENGI_PRECISION_INLINE bool finite_input(float x) {
    return (__builtin_bit_cast(unsigned int, x) & 0x7fffffffu) < 0x7f800000u;
}
#endif

SENGI_PRECISION_INLINE float fadd_rd(float a, float b) {
#if defined(__CUDACC__)
    return __fadd_rd(a, b);
#else
    if (!finite_input(a) || !finite_input(b))
        return fadd_rn(a, b);
    const auto sum = two_sum(a, b);
    return sum.lo < 0.0f || sum.hi > 0x1.fffffep127f ? step(sum.hi, false) : sum.hi;
#endif
}

SENGI_PRECISION_INLINE float fadd_ru(float a, float b) {
#if defined(__CUDACC__)
    return __fadd_ru(a, b);
#else
    if (!finite_input(a) || !finite_input(b))
        return fadd_rn(a, b);
    const auto sum = two_sum(a, b);
    return sum.lo > 0.0f || sum.hi < -0x1.fffffep127f ? step(sum.hi, true) : sum.hi;
#endif
}

SENGI_PRECISION_INLINE float fsub_rd(float a, float b) {
#if defined(__CUDACC__)
    return __fsub_rd(a, b);
#else
    return fadd_rd(a, -b);
#endif
}

// These enclosure helpers consume nonnegative inputs. One upward step
// encloses a rounded host product or quotient, including subnormal results.
SENGI_PRECISION_INLINE float fmul_ru(float a, float b) {
#if defined(__CUDACC__)
    return __fmul_ru(a, b);
#else
    const float product = fmul_rn(a, b);
    return a == 0.0f || b == 0.0f || !finite_input(a) || !finite_input(b)
        ? product : step(product, true);
#endif
}

SENGI_PRECISION_INLINE float fmul_rd(float a, float b) {
#if defined(__CUDACC__)
    return __fmul_rd(a, b);
#else
    const float product = fmul_rn(a, b);
    return product == 0.0f || !finite_input(a) || !finite_input(b)
        ? product : step(product, false);
#endif
}

SENGI_PRECISION_INLINE float fdiv_ru(float a, float b) {
#if defined(__CUDACC__)
    return __fdiv_ru(a, b);
#else
    const float quotient = fdiv_rn(a, b);
    return a == 0.0f || !finite_input(a) || !finite_input(b)
        ? quotient : step(quotient, true);
#endif
}

} // namespace precision_detail

// Outward square roots for nonnegative bounds. Host IEEE sqrt plus
// one adjacent step encloses the root without changing rounding mode.
SENGI_PRECISION_INLINE float sqrt_down(float x) {
#if defined(__CUDACC__)
    return __fsqrt_rd(x);
#else
    const float root = precision_detail::fsqrt_rn(x);
    return x == 0.0f || !precision_detail::finite_input(x)
        ? root : precision_detail::step(root, false);
#endif
}

SENGI_PRECISION_INLINE float sqrt_up(float x) {
#if defined(__CUDACC__)
    return __fsqrt_ru(x);
#else
    const float root = precision_detail::fsqrt_rn(x);
    return x == 0.0f || !precision_detail::finite_input(x)
        ? root : precision_detail::step(root, true);
#endif
}

enum class Round { nearest, down, up };

template <Round R>
SENGI_PRECISION_INLINE float round_value(float x) {
    return x;
}

// Correct rounding of the represented sum of a normalized pair. In range,
// RN has relative error <= u and directed rounding has error <= 2u.
template <Round R>
SENGI_PRECISION_INLINE float round_value(FloatPair x) {
    if constexpr (R == Round::nearest)
        return x.hi;
    if constexpr (R == Round::down)
        return ::bvh::precision_detail::fadd_rd(x.hi, x.lo);
    if constexpr (R == Round::up)
        return ::bvh::precision_detail::fadd_ru(x.hi, x.lo);
}

// Exact lift of either policy's represented value.
SENGI_PRECISION_INLINE FloatPair as_pair(float x) { return {x, 0.0f}; }
SENGI_PRECISION_INLINE FloatPair as_pair(FloatPair x) { return x; }

// Given a nonnegative upper bound on the absolute mathematical error,
// subtract/add it outward from a directed endpoint of the stored value.
template <typename Value>
SENGI_PRECISION_INLINE float lower_enclosure(Value x, float error) {
    return ::bvh::precision_detail::fsub_rd(round_value<Round::down>(x), error);
}

template <typename Value>
SENGI_PRECISION_INLINE float upper_enclosure(Value x, float error) {
    return ::bvh::precision_detail::fadd_ru(round_value<Round::up>(x), error);
}

// Convert a relative bound b < 1 on |stored - exact| / |exact| to
// an absolute upper bound via |exact| <= |stored| / (1 - b).
template <typename Value>
SENGI_PRECISION_INLINE float relative_error_enclosure(Value x, float bound) {
    const float magnitude = fmaxf(fabsf(round_value<Round::down>(x)),
                                  fabsf(round_value<Round::up>(x)));
    // Scale by the outward factor before multiplying so that flush-to-zero
    // cannot discard a subnormal numerator whose quotient would be normal.
    const float factor = ::bvh::precision_detail::fdiv_ru(bound, ::bvh::precision_detail::fsub_rd(1.0f, bound));
    return ::bvh::precision_detail::fmul_ru(magnitude, factor);
}

namespace precision_detail {

// The sign and lexicographic comparison are exact by monotonicity of
// round-to-nearest and disjoint rounding cells for unequal heads.
SENGI_PRECISION_INLINE int compare(float a, float b) {
    return (a > b) - (a < b);
}

SENGI_PRECISION_INLINE int compare(FloatPair a, FloatPair b) {
    return a.hi == b.hi ? compare(a.lo, b.lo) : compare(a.hi, b.hi);
}

// DW error bounds apply to normalized pairs with finite, normal-range
// intermediate arithmetic and representable EFT residuals. Here u = 2^-24.
// References: Joldes, Muller and Popescu (JMP), doi:10.1145/3121432.

// Algorithm 4, Theorem 2.2: <= 2u^2 relative error.
SENGI_PRECISION_INLINE FloatPair add(FloatPair a, float b) {
    const auto sum = two_sum(a.hi, b);
    return fast_two_sum(sum.hi, ::bvh::precision_detail::fadd_rn(sum.lo, a.lo));
}

// Algorithm 6, Theorem 3.1: < 3u^2 + 13u^3, even under cancellation.
SENGI_PRECISION_INLINE FloatPair add(FloatPair a, FloatPair b) {
    const auto high = two_sum(a.hi, b.hi);
    const auto low = two_sum(a.lo, b.lo);
    const auto joined = fast_two_sum(high.hi, ::bvh::precision_detail::fadd_rn(high.lo, low.hi));
    return fast_two_sum(joined.hi, ::bvh::precision_detail::fadd_rn(low.lo, joined.lo));
}

// Algorithm 9, Theorem 4.3: <= 2u^2 relative error.
SENGI_PRECISION_INLINE FloatPair mul(FloatPair a, float b) {
    const auto product = two_prod(a.hi, b);
    return fast_two_sum(product.hi, ::bvh::precision_detail::fmaf_rn(a.lo, b, product.lo));
}

// JMP Algorithm 11. Muller and Rideau, Theorem 2.7
// (doi:10.1145/3484514): <= 5u^2/(1+u)^2 relative error.
SENGI_PRECISION_INLINE FloatPair mul(FloatPair a, FloatPair b) {
    const auto high = two_prod(a.hi, b.hi);
    const float cross = ::bvh::precision_detail::fmul_rn(a.hi, b.lo);
    const float tail = ::bvh::precision_detail::fmaf_rn(a.lo, b.hi, cross);
    return fast_two_sum(high.hi, ::bvh::precision_detail::fadd_rn(high.lo, tail));
}

// Algorithm 15, Theorem 6.2: <= 3u^2 relative error. The first FMA
// residual is exact (JMP Property 6.1) when it is representable.
SENGI_PRECISION_INLINE FloatPair div(FloatPair a, float b) {
    const float head = ::bvh::precision_detail::fdiv_rn(a.hi, b);
    const float residual = ::bvh::precision_detail::fmaf_rn(-head, b, a.hi);
    const float tail = ::bvh::precision_detail::fdiv_rn(::bvh::precision_detail::fadd_rn(residual, a.lo), b);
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
SENGI_PRECISION_INLINE FloatPair div(FloatPair a, FloatPair b) {
    const float head = ::bvh::precision_detail::fdiv_rn(a.hi, b.hi);
    const float high = ::bvh::precision_detail::fmaf_rn(-head, b.hi, a.hi);
    const float residual = ::bvh::precision_detail::fmaf_rn(-head, b.lo, high);
    return fast_two_sum(head, ::bvh::precision_detail::fdiv_rn(::bvh::precision_detail::fadd_rn(residual, a.lo), b.hi));
}

// Lefevre et al. (doi:10.1145/3568672), Algorithm 8 and Theorem 3.6:
// <= (25/8)u^2 relative error for positive x >= 2^-102. Zero is exact.
SENGI_PRECISION_INLINE FloatPair sqrt(FloatPair x) {
    if (x.hi == 0.0f)
        return x;
    const float head = ::bvh::precision_detail::fsqrt_rn(x.hi);
    const float residual = ::bvh::precision_detail::fmaf_rn(-head, head, x.hi);
    const float tail = ::bvh::precision_detail::fdiv_rn(::bvh::precision_detail::fadd_rn(residual, x.lo), ::bvh::precision_detail::fadd_rn(head, head));
    return fast_two_sum(head, tail);
}

}  // namespace precision_detail
}  // namespace bvh
