#pragma once

#if defined(__CUDACC__)
#define SENGI_PRECISION_INLINE __device__ __forceinline__
#else
#define SENGI_PRECISION_INLINE inline
#if defined(WP_NO_CRT)
#include "crt.h"
#else
#include <cmath>
#endif
#endif

namespace bvh::precision_detail {

#if defined(__CUDACC__)
#define SENGI_ROUND_BINARY(name, expression) \
    SENGI_PRECISION_INLINE float name(float a, float b) { return __##name(a, b); }
#else
// The volatile store makes each rounding point explicit and prevents
// contraction and reassociation across operations in host code.
#define SENGI_ROUND_BINARY(name, expression) \
    SENGI_PRECISION_INLINE float name(float a, float b) { volatile float r = expression; return r; }
#endif

SENGI_ROUND_BINARY(fadd_rn, a + b)
SENGI_ROUND_BINARY(fsub_rn, a - b)
SENGI_ROUND_BINARY(fmul_rn, a * b)
SENGI_ROUND_BINARY(fdiv_rn, a / b)
#undef SENGI_ROUND_BINARY

SENGI_PRECISION_INLINE float fmaf_rn(float a, float b, float c) {
#if defined(__CUDACC__)
    return __fmaf_rn(a, b, c);
#elif defined(WP_NO_CRT)
    return fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

SENGI_PRECISION_INLINE float fsqrt_rn(float x) {
#if defined(__CUDACC__)
    return __fsqrt_rn(x);
#elif defined(WP_NO_CRT)
    return sqrtf(x);
#else
    return std::sqrt(x);
#endif
}

// Ray bounds can have normal products of subnormal reciprocals and
// large offsets. Keep these instructions independent of CUDA FTZ.
SENGI_PRECISION_INLINE float reciprocal_preserve_subnormal(float x) {
#if defined(__CUDACC__)
    float result;
    asm("rcp.rn.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
#else
    return 1.0f / x;
#endif
}

SENGI_PRECISION_INLINE float multiply_preserve_subnormal(float a, float b) {
#if defined(__CUDACC__)
    float result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
#else
    return fmul_rn(a, b);
#endif
}

#if !defined(__CUDACC__)
// Adjacent IEEE binary32 endpoint. This is also available in Warp's no-CRT JIT.
SENGI_PRECISION_INLINE float step(float x, bool up) {
    auto bits = __builtin_bit_cast(unsigned int, x);
    const auto magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u || (magnitude == 0x7f800000u && up == (x > 0.0f)))
        return x;
    if (magnitude == 0)
        return __builtin_bit_cast(float, up ? 1u : 0x80000001u);
    bits += up == (x > 0.0f) ? 1u : -1u;
    return __builtin_bit_cast(float, bits);
}
#endif

} // namespace bvh::precision_detail
