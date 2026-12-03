#pragma once

namespace bvh {
CUDA_CALLABLE inline uint32_t float_bits(float value) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(value);
#else
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
#endif
}

CUDA_CALLABLE inline float float_from_bits(uint32_t bits) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

CUDA_CALLABLE inline float quiet_nan() {
    return float_from_bits(0x7fc00000u);
}
} // namespace bvh
