#pragma once
#include "builtin.h"

namespace bvh {

CUDA_CALLABLE inline uint32_t triangle_vertex_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

CUDA_CALLABLE inline float triangle_vertex_float(uint32_t bits) {
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

} // namespace bvh
