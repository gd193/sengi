#pragma once

#if defined(__CUDA_ARCH__)

namespace bvh {

// Binary32 unevaluated sum. Normalized pairs satisfy hi == RN(hi + lo).
struct FloatPair {
    float hi;
    float lo;
};

namespace precision_detail {

// Ogita, Rump and Oishi (2005), Algorithm 3.1, with the head supplied by
// the caller. All intermediate results must be finite.
__device__ __forceinline__ float sum_tail(float a, float b, float head) {
    const float v = __fsub_rn(head, a);
    return __fadd_rn(__fsub_rn(a, __fsub_rn(head, v)), __fsub_rn(b, v));
}

}  // namespace precision_detail

// The transforms preserve the exact real result in the two words when
// intermediates are finite and nonzero subnormal words need not be flushed.
__device__ __forceinline__ FloatPair two_sum(float a, float b) {
    const float head = __fadd_rn(a, b);
    return {head, precision_detail::sum_tail(a, b, head)};
}

// Ogita et al., Algorithm 1.1. Requires |a| >= |b|.
__device__ __forceinline__ FloatPair fast_two_sum(float a, float b) {
    const float head = __fadd_rn(a, b);
    return {head, __fsub_rn(b, __fsub_rn(head, a))};
}

__device__ __forceinline__ FloatPair two_diff(float a, float b) {
    const float head = __fsub_rn(a, b);
    return {head, precision_detail::sum_tail(a, -b, head)};
}

// Ogita et al., Algorithm 3.5. The product and its residual must fit
// binary32. Normal input binade exponents summing to >= -103 suffice for
// residual representability with gradual underflow.
__device__ __forceinline__ FloatPair two_prod(float a, float b) {
    const float head = __fmul_rn(a, b);
    return {head, __fmaf_rn(a, b, -head)};
}

}  // namespace bvh

#endif
