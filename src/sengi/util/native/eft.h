#pragma once

#include "precision_rounding.h"
namespace bvh {

// Binary32 unevaluated sum. Normalized pairs satisfy hi == RN(hi + lo).
struct FloatPair {
    float hi;
    float lo;
};

namespace precision_detail {

// Ogita, Rump and Oishi (2005), Algorithm 3.1, with the head supplied by
// the caller. All intermediate results must be finite.
SENGI_PRECISION_INLINE float sum_tail(float a, float b, float head) {
    const float v = ::bvh::precision_detail::fsub_rn(head, a);
    return ::bvh::precision_detail::fadd_rn(::bvh::precision_detail::fsub_rn(a, ::bvh::precision_detail::fsub_rn(head, v)), ::bvh::precision_detail::fsub_rn(b, v));
}

}  // namespace precision_detail

// The transforms preserve the exact real result in the two words when
// intermediates are finite and nonzero subnormal words need not be flushed.
SENGI_PRECISION_INLINE FloatPair two_sum(float a, float b) {
    const float head = ::bvh::precision_detail::fadd_rn(a, b);
    return {head, precision_detail::sum_tail(a, b, head)};
}

// Ogita et al., Algorithm 1.1. Requires |a| >= |b|.
SENGI_PRECISION_INLINE FloatPair fast_two_sum(float a, float b) {
    const float head = ::bvh::precision_detail::fadd_rn(a, b);
    return {head, ::bvh::precision_detail::fsub_rn(b, ::bvh::precision_detail::fsub_rn(head, a))};
}

SENGI_PRECISION_INLINE FloatPair two_diff(float a, float b) {
    const float head = ::bvh::precision_detail::fsub_rn(a, b);
    return {head, precision_detail::sum_tail(a, -b, head)};
}

// Ogita et al., Algorithm 3.5. The product and its residual must fit
// binary32. Normal input binade exponents summing to >= -103 suffice for
// residual representability with gradual underflow.
SENGI_PRECISION_INLINE FloatPair two_prod(float a, float b) {
    const float head = ::bvh::precision_detail::fmul_rn(a, b);
    return {head, ::bvh::precision_detail::fmaf_rn(a, b, -head)};
}

}  // namespace bvh
