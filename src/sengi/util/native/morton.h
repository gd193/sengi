#pragma once

namespace bvh {

namespace morton_detail {

CUDA_CALLABLE inline wp::uint64 spread2(wp::uint64 x) {
    x = (x | (x << 16)) & 0x0000ffff0000ffffULL;
    x = (x | (x <<  8)) & 0x00ff00ff00ff00ffULL;
    x = (x | (x <<  4)) & 0x0f0f0f0f0f0f0f0fULL;
    x = (x | (x <<  2)) & 0x3333333333333333ULL;
    return (x | (x << 1)) & 0x5555555555555555ULL;
}

CUDA_CALLABLE inline wp::uint64 spread3(wp::uint64 x) {
    x = (x | (x << 32)) & 0x001f00000000ffffULL;
    x = (x | (x << 16)) & 0x001f0000ff0000ffULL;
    x = (x | (x <<  8)) & 0x100f00f00f00f00fULL;
    x = (x | (x <<  4)) & 0x10c30c30c30c30c3ULL;
    return (x | (x << 2)) & 0x1249249249249249ULL;
}

// A subnormal offset can span several cells at a large, finite scale.
// Use gradual underflow even when the caller compiles with fast math.
CUDA_CALLABLE inline float offset(float point, float lower) {
#if defined(__CUDA_ARCH__)
    float result;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(point), "f"(lower));
    return result;
#else
    return point - lower;
#endif
}

template<int Bits>
CUDA_CALLABLE inline wp::uint64 quantize(float point, float lower, float scale) {
    constexpr float last_cell = float((1u << Bits) - 1u);
    const float delta = offset(point, lower);
#if defined(__CUDA_ARCH__)
    float scaled;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(scaled) : "f"(delta), "f"(scale));
#else
    const float scaled = delta * scale;
#endif
    return wp::uint32(wp::min(wp::max(scaled, 0.0f), last_cell));
}

}  // namespace morton_detail

#if defined(__CUDA_ARCH__)
template<bool Upper, unsigned N>
inline __device__ wp::vec_t<N, float> morton_bound(
    const wp::vec_t<N, float>& a, const wp::vec_t<N, float>& b
) {
    wp::vec_t<N, float> bound;
    for (unsigned axis = 0; axis < N; ++axis) {
        float value;
        if constexpr (Upper)
            asm("max.f32 %0, %1, %2;" : "=f"(value) : "f"(a[axis]), "f"(b[axis]));
        else
            asm("min.f32 %0, %1, %2;" : "=f"(value) : "f"(a[axis]), "f"(b[axis]));
        bound[axis] = value;
    }
    return bound;
}

template<unsigned N>
inline __device__ wp::vec_t<N, float> morton_scale(
    const wp::vec_t<N, float>& lower, const wp::vec_t<N, float>& upper, int key_bits
) {
    wp::vec_t<N, float> scale;
    const float cells = float(1u << (key_bits / N));
    for (unsigned axis = 0; axis < N; ++axis) {
        const float extent = morton_detail::offset(upper[axis], lower[axis]);
        // Round the FP32 division once per axis. The fast reciprocal can
        // shift the highest 24-bit coordinates by two cells.
        scale[axis] = extent == 0.0f ? 0.0f : __fdiv_rn(cells, extent);
    }
    return scale;
}
#endif

CUDA_CALLABLE inline wp::uint64 morton_code(wp::vec2 p, wp::vec2 lower, wp::vec2 scale) {
    using namespace morton_detail;
    const auto x = spread2(quantize<24>(p[0], lower[0], scale[0]));
    const auto y = spread2(quantize<24>(p[1], lower[1], scale[1]));
    return x | (y << 1);
}

CUDA_CALLABLE inline wp::uint64 morton_code(wp::vec3 p, wp::vec3 lower, wp::vec3 scale) {
    using namespace morton_detail;
    const auto x = spread3(quantize<21>(p[0], lower[0], scale[0]));
    const auto y = spread3(quantize<21>(p[1], lower[1], scale[1]));
    const auto z = spread3(quantize<21>(p[2], lower[2], scale[2]));
    return x | (y << 1) | (z << 2);
}

}  // namespace bvh
