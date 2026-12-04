#pragma once

#include "compensated.h"

#if defined(__CUDA_ARCH__)

namespace bvh::precision_detail {

using Vec2 = PrecisionVec2<float>;
using Vec3 = PrecisionVec3<float>;

enum class SignStage { filter, heads, first_order, full, scaled, cutoff };
constexpr int undecided = 2;

template <bool Record>
__device__ __forceinline__ int sign_result(int sign, SignStage stage) {
    if constexpr (Record)
        return 3 * static_cast<int>(stage) + sign + 1;
    return sign;
}

// Shewchuk (1997), Theorem 10: grow an increasing, nonoverlapping expansion
// in place. The number of output words never exceeds the old size plus one.
template <int Capacity>
struct Expansion {
    float words[Capacity];
    // Keep the dynamic length in local storage. This prevents specialization
    // of the grow loops to transient lengths and keeps refinement registers bounded.
    volatile int size = 0;

    __device__ void grow(float word) {
        if (word == 0.0f)
            return;
        int next = 0;
        const int length = size;
        #pragma unroll 1
        for (int i = 0; i < length; ++i) {
            const auto joined = two_sum(word, words[i]);
            if (joined.lo != 0.0f)
                words[next++] = joined.lo;
            word = joined.hi;
        }
        if (word != 0.0f)
            words[next++] = word;
        size = next;
    }

    __device__ void product(float a, float b) {
        const auto term = two_prod(a, b);
        grow(term.lo);
        grow(term.hi);
    }

    __device__ void product(float a, float b, float c) {
        const auto term = two_prod(a, b);
        product(term.lo, c);
        product(term.hi, c);
    }

    __device__ int sign() const {
        const int length = size;
        return length == 0 ? 0 : Fp32::sign(words[length - 1]);
    }

    // Only the largest word can supply the candidate sign. Bound all
    // other words and the caller's missing monomials away from zero.
    __device__ int certify(float radius) const {
        const int length = size;
        #pragma unroll 1
        for (int i = 0; i + 1 < length; ++i)
            radius = __fadd_ru(radius, fabsf(words[i]));
        return length != 0 && fabsf(words[length - 1]) > radius
            ? Fp32::sign(words[length - 1]) : undecided;
    }
};

// Nonzero input binades in [-39,56] (2D) and [-19,35] (3D) suffice.
// Input least-bit exponents are at least floor_exp-23. Every expansion
// word lies on the degree-d input lattice, so its nonzero terms are
// normal even under FTZ. Absolute monomial mass including exact
// differences is < 2^119 in 2D and < 2^117 in 3D. There is headroom
// for the EFT virtual quantities and rounded absolute sums.
template <int Low, int High>
__device__ __forceinline__ bool in_sign_range(float x) {
    const unsigned int magnitude = __float_as_uint(x) & 0x7fffffffu;
    const unsigned int exponent = (magnitude >> 23) - static_cast<unsigned int>(127 + Low);
    return magnitude == 0 || exponent <= static_cast<unsigned int>(High - Low);
}

__device__ __forceinline__ bool in_sign_range(Vec2 a) {
    return in_sign_range<-39, 56>(a.x) && in_sign_range<-39, 56>(a.y);
}

__device__ __forceinline__ bool in_sign_range(Vec3 a) {
    return in_sign_range<-19, 35>(a.x) && in_sign_range<-19, 35>(a.y)
        && in_sign_range<-19, 35>(a.z);
}

struct SignFilter {
    float determinant;
    float permanent;

    template <int Scale>
    __device__ __forceinline__ int certify() const {
        if (permanent == 0.0f)
            return 0;
        // A flushed threshold could falsely certify a cancellation. A tiny
        // permanent always proceeds to the expansion, where words are normal.
        if (permanent < 0x1p-100f)
            return undecided;
        return fabsf(determinant) > __fmul_ru(Scale * 0x1p-24f, permanent)
            ? Fp32::sign(determinant) : undecided;
    }
};

__device__ __forceinline__ Vec2 difference(Vec2 a, Vec2 p) {
    return {__fsub_rn(a.x, p.x), __fsub_rn(a.y, p.y)};
}

__device__ __forceinline__ Vec3 difference(Vec3 a, Vec3 p) {
    return {__fsub_rn(a.x, p.x), __fsub_rn(a.y, p.y), __fsub_rn(a.z, p.z)};
}

// Semi-static filter uses the same grouping for signed and absolute
// monomials, and explicitly rounds each step. If k is the depth, then
// error <= gamma(k)*P and permanent >= (1-u)^k*P. The multipliers
// 8u (k=4 or 5) and 16u (k=8) bound gamma(k)/(1-u)^k.
__device__ __forceinline__ SignFilter sign_filter(Vec2 a, Vec2 b) {
    const float lhs = __fmul_rn(a.x, b.y);
    const float rhs = __fmul_rn(a.y, b.x);
    return {__fsub_rn(lhs, rhs), __fadd_rn(fabsf(lhs), fabsf(rhs))};
}

__device__ __forceinline__ SignFilter sign_filter(Vec3 a, Vec3 b, Vec3 c) {
    const auto x = sign_filter({a.y, a.z}, {b.y, b.z});
    const auto y = sign_filter({a.z, a.x}, {b.z, b.x});
    const auto z = sign_filter({a.x, a.y}, {b.x, b.y});
    const float dx = __fmul_rn(x.determinant, c.x);
    const float dy = __fmul_rn(y.determinant, c.y);
    const float dz = __fmul_rn(z.determinant, c.z);
    const float px = __fmul_rn(x.permanent, fabsf(c.x));
    const float py = __fmul_rn(y.permanent, fabsf(c.y));
    const float pz = __fmul_rn(z.permanent, fabsf(c.z));
    return {__fadd_rn(__fadd_rn(dx, dy), dz), __fadd_rn(__fadd_rn(px, py), pz)};
}

// An omitted difference tail has magnitude <= u/(1-u) times its head.
// With k <= 8 rounded steps in the permanent, d=2 or 3, 3u or 4u
// dominates ((1-u)^(-d)-1)/(1-u)^k, respectively.
template <int Degree>
__device__ __forceinline__ float missing_tails(float permanent) {
    return __fmul_ru((Degree + 1) * 0x1p-24f, fmaxf(permanent, 0x1p-100f));
}

// Shewchuk's first-order correction for orientation in 2D, with an
// outward bound for this FMA-expansion schedule. The head estimate has
// <= gamma(3)*sum(abs(words)) error. The four first-order monomials have
// mass <= 2u/(1-u) times the head permanent and depth <= 3. The second-
// order remainder costs <= (u/(1-u))^2*P_head. Including the center
// addition and rounding of the permanent, the radius bounds all these
// contributions. Floors keep the nonzero radius terms normal under FTZ.
__device__ inline int certify_first_order(const Expansion<12>& sum,
                                          float correction, float permanent) {
    if (permanent < 0x1p-75f)
        return undecided;
    float head = 0.0f;
    float mass = 0x1p-100f;
    const int length = sum.size;
    #pragma unroll 1
    for (int i = 0; i < length; ++i) {
        head = __fadd_rn(head, sum.words[i]);
        mass = __fadd_ru(mass, fabsf(sum.words[i]));
    }
    const float estimate = __fadd_rn(head, correction);
    const float radius = __fadd_ru(__fmul_ru(0x1p-19f, mass),
                                  __fmul_ru(0x1p-42f, permanent));
    return fabsf(estimate) > radius ? Fp32::sign(estimate) : undecided;
}

// Normalize the significand by bit manipulation, including input
// subnormals, then apply an exact power-of-two scale per axis. The
// most significant input reaches High. Coordinates more than High-Low
// binades below their axis maximum become zero. The predicates sign
// this cutoff tuple exactly. A cutoff can change the original sign if
// larger monomials cancel or a discarded coordinate is decisive.
// The absolute binary32 encoding is ordered by magnitude. Scan it before
// decoding so each axis needs only one maximum exponent calculation.
__device__ inline int sign_exponent(unsigned int magnitude) {
    const int field = static_cast<int>(magnitude >> 23);
    return field == 0 ? -118 - __clz(magnitude) : field - 127;
}

template <int Low>
__device__ float scale_coordinate(float value, int shift, bool& discarded) {
    const unsigned int bits = __float_as_uint(value);
    const unsigned int magnitude = bits & 0x7fffffffu;
    if (magnitude == 0)
        return value;
    const int e = sign_exponent(magnitude) + shift;
    if (e < Low) {
        discarded = true;
        return 0.0f;
    }
    const int leading = __clz(magnitude);
    const unsigned int significand = magnitude << (leading > 8 ? leading - 8 : 0);
    return __uint_as_float((bits & 0x80000000u) | (significand & 0x007fffffu)
                           | (static_cast<unsigned int>(e + 127) << 23));
}

template <int Dimension>
__device__ bool check_range(float x) {
    if constexpr (Dimension == 2)
        return in_sign_range<-39, 56>(x);
    else
        return in_sign_range<-19, 35>(x);
}

// Array indexing keeps the refinement's live state bounded. The local
// storage is private to the calling thread and stays in the refinement.
template <int Dimension, int Rows>
struct SignRows {
    volatile float points[Rows][Dimension];
    float permanent = 0.0f;

    __device__ bool needs_scaling() const {
        for (int row = 0; row < Rows; ++row)
            for (int axis = 0; axis < Dimension; ++axis)
                if (!check_range<Dimension>(points[row][axis]))
                    return true;
        return false;
    }

    __device__ bool scale() {
        bool discarded = false;
        #pragma unroll 1
        for (int axis = 0; axis < Dimension; ++axis) {
            unsigned int maximum = 0;
            #pragma unroll 1
            for (int row = 0; row < Rows; ++row) {
                const unsigned int magnitude = __float_as_uint(points[row][axis]) & 0x7fffffffu;
                maximum = maximum > magnitude ? maximum : magnitude;
            }
            if (!maximum)
                continue;
            const int shift = (Dimension == 2 ? 56 : 35) - sign_exponent(maximum);
            #pragma unroll 1
            for (int row = 0; row < Rows; ++row)
                points[row][axis] = scale_coordinate<Dimension == 2 ? -39 : -19>(
                    points[row][axis], shift, discarded);
        }
        return discarded;
    }
};

// Two applications of Shewchuk's Two_One_Sum give the exact four-word
// expansion of the signed products without dynamic grow loops in Stage B.
template <int Capacity>
__device__ void head_cross(Expansion<Capacity>& sum,
                           const volatile float* a, const volatile float* b) {
    const auto lhs = two_prod(a[0], b[1]);
    const auto rhs = two_prod(-a[1], b[0]);
    const auto low = two_sum(lhs.lo, rhs.lo);
    const auto mid = two_sum(lhs.hi, low.hi);
    const auto next = two_sum(mid.lo, rhs.hi);
    const auto high = two_sum(mid.hi, next.hi);
    sum.words[0] = low.lo;
    sum.words[1] = next.lo;
    sum.words[2] = high.lo;
    sum.words[3] = high.hi;
    sum.size = high.hi != 0.0f ? 4 : high.lo != 0.0f ? 3
        : next.lo != 0.0f ? 2 : low.lo != 0.0f ? 1 : 0;
}

template <int Capacity>
__device__ void accumulate_terms(Expansion<Capacity>& sum, const volatile float* a,
                                 const volatile float* b, const volatile float* c) {
    #pragma unroll 1
    for (int axis = 0; axis < 3; ++axis) {
        const int j = axis == 2 ? 0 : axis + 1;
        const int k = axis == 0 ? 2 : axis - 1;
        const float factor = c[axis];
        sum.product(a[j], b[k], factor);
        sum.product(-a[k], b[j], factor);
    }
}

template <bool Record, int Dimension, bool Orient>
__device__ __forceinline__ int refine(SignRows<Dimension, Dimension + Orient>& data) {
    constexpr int Rows = Dimension + static_cast<int>(Orient);
    constexpr int HeadTerms = Dimension == 2 ? 4 : 24;
    constexpr int Capacity = Dimension == 2 ? 12 : Orient ? 192 : HeadTerms;
    float permanent = data.permanent;
    const bool scaled = Dimension == 2 ? permanent == 0.0f : data.needs_scaling();
    const bool discarded = scaled && data.scale();
    const auto result = [&](int sign, SignStage stage) {
        if constexpr (Record) {
            if (scaled)
                stage = discarded ? SignStage::cutoff : SignStage::scaled;
        }
        return sign_result<Record>(sign, stage);
    };
    if constexpr (Dimension == 2) {
        if (scaled) {
            const Vec2 p{data.points[0][0], data.points[0][1]};
            const Vec2 x{data.points[1][0], data.points[1][1]};
            const Vec2 y{data.points[2][0], data.points[2][1]};
            const auto filter = sign_filter(difference(x, p), difference(y, p));
            const int filtered = filter.certify<8>();
            if (filtered != undecided)
                return result(filtered, SignStage::filter);
            permanent = filter.permanent;
        }
    }

    // Replace coordinate rows with rounded difference heads and save tails
    // locally. A raw determinant uses its three input rows directly.
    volatile float tails[Dimension][Dimension];
    volatile float heads2[2][2];
    unsigned int present = 0;
    if constexpr (Orient) {
        for (int row = 0; row < Dimension; ++row) {
            #pragma unroll 1
            for (int axis = 0; axis < Dimension; ++axis) {
                const auto x = two_diff(data.points[row + 1][axis], data.points[0][axis]);
                if constexpr (Dimension == 2)
                    heads2[row][axis] = x.hi;
                else
                    data.points[row + 1][axis] = x.hi;
                tails[row][axis] = x.lo;
                if (x.lo != 0.0f)
                    present |= 1u << row;
            }
        }
    }

    const auto* a = Dimension == 2 ? heads2[0] : data.points[Orient];
    const auto* b = Dimension == 2 ? heads2[1] : data.points[Orient + 1];
    const auto* c = data.points[Rows - 1];
    if constexpr (Dimension == 3) {
        const auto filter = sign_filter({a[0], a[1], a[2]}, {b[0], b[1], b[2]}, {c[0], c[1], c[2]});
        if (scaled) {
            const int filtered = filter.template certify<Orient ? 16 : 8>();
            if (filtered != undecided)
                return result(filtered, SignStage::filter);
        }
        permanent = filter.permanent;
    }

    Expansion<Capacity> sum;
    if constexpr (Dimension == 2)
        head_cross(sum, a, b);
    else
        accumulate_terms(sum, a, b, c);
    if (!Orient || !present)
        return result(sum.sign(), SignStage::heads);
    const int head_sign = sum.certify(missing_tails<Dimension>(permanent));
    if (head_sign != undecided)
        return result(head_sign, SignStage::heads);
    if constexpr (Dimension == 2 && Orient) {
        const auto first = sign_filter({a[0], a[1]}, {tails[1][0], tails[1][1]});
        const auto second = sign_filter({tails[0][0], tails[0][1]}, {b[0], b[1]});
        const int corrected_sign = certify_first_order(
            sum, __fadd_rn(first.determinant, second.determinant), permanent);
        if (corrected_sign != undecided)
            return result(corrected_sign, SignStage::first_order);
    }
    // Evaluate each nonempty subset of rows with nonzero tails. By
    // multilinearity, these terms plus the head determinant are exact.
    if constexpr (Dimension == 2) {
        // A 2D orientation is the sum of three raw 2x2 determinants by
        // multilinearity. Six two-products need at most twelve limbs.
        volatile float terms[12];
        #pragma unroll 1
        for (int term = 0; term < 6; ++term) {
            const int row = term / 2;
            const int next = row == 2 ? 0 : row + 1;
            const int axis = term % 2;
            const float a = data.points[row][axis];
            const float b = data.points[next][1 - axis];
            const auto product = two_prod(axis == 0 ? a : -a, b);
            terms[2 * term] = product.lo;
            terms[2 * term + 1] = product.hi;
        }
        sum.size = 0;
        #pragma unroll 1
        for (int i = 0; i < 12; ++i)
            sum.grow(terms[i]);
    } else {
        for (unsigned int mask = present; mask; mask = (mask - 1) & present) {
            const auto* x = mask & 1 ? tails[0] : a;
            const auto* y = mask & 2 ? tails[1] : b;
            const auto* z = mask & 4 ? tails[2] : c;
            accumulate_terms(sum, x, y, z);
        }
    }
    return result(sum.sign(), SignStage::full);
}

struct Orient2dFilter {
    int sign;
    float permanent;
};

__device__ __forceinline__ Orient2dFilter try_orient2d_sign(Vec2 p, Vec2 a, Vec2 b) {
    if (!(in_sign_range(p) && in_sign_range(a) && in_sign_range(b)))
        return {undecided, 0.0f};
    const auto filter = sign_filter(difference(a, p), difference(b, p));
    return {filter.certify<8>(), filter.permanent};
}

template <bool Orient>
__device__ __forceinline__ int try_sign3(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    if (!(in_sign_range(p) && in_sign_range(a) && in_sign_range(b) && in_sign_range(c)))
        return undecided;
    const auto ah = Orient ? difference(a, p) : a;
    const auto bh = Orient ? difference(b, p) : b;
    const auto ch = Orient ? difference(c, p) : c;
    return sign_filter(ah, bh, ch).certify<Orient ? 16 : 8>();
}

template <bool Record = false>
__device__ __forceinline__ int orient2d_sign(Vec2 p, Vec2 a, Vec2 b) {
    const auto result = try_orient2d_sign(p, a, b);
    if (result.sign != undecided)
        return sign_result<Record>(result.sign, SignStage::filter);
    SignRows<2, 3> data{{{p.x, p.y}, {a.x, a.y}, {b.x, b.y}}, result.permanent};
    return refine<Record, 2, true>(data);
}

template <bool Record = false, bool Orient = true>
__device__ __forceinline__ int sign3(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    const int result = try_sign3<Orient>(p, a, b, c);
    if (result != undecided)
        return sign_result<Record>(result, SignStage::filter);
    if constexpr (Orient) {
        SignRows<3, 4> data{{{p.x, p.y, p.z}, {a.x, a.y, a.z}, {b.x, b.y, b.z}, {c.x, c.y, c.z}}};
        return refine<Record, 3, true>(data);
    } else {
        SignRows<3, 3> data{{{a.x, a.y, a.z}, {b.x, b.y, b.z}, {c.x, c.y, c.z}}};
        return refine<Record, 3, false>(data);
    }
}

}  // namespace bvh::precision_detail

namespace bvh {

// Policy-independent signs in {-1, 0, +1} for finite input coordinates.
// Orientation signs use the rows a-p, b-p and c-p. Raw det3 signs the
// given rows. Per-axis power-of-two scaling preserves the sign when
// the input span fits; see scale_coordinate for the cutoff on wider spans.
__device__ __forceinline__ int orient2d_sign(PrecisionVec2<float> p, PrecisionVec2<float> a,
                                              PrecisionVec2<float> b) {
    return precision_detail::orient2d_sign(p, a, b);
}

__device__ __forceinline__ int orient3d_sign(PrecisionVec3<float> p, PrecisionVec3<float> a,
                                              PrecisionVec3<float> b, PrecisionVec3<float> c) {
    return precision_detail::sign3(p, a, b, c);
}

__device__ __forceinline__ int det3_sign(PrecisionVec3<float> a, PrecisionVec3<float> b,
                                          PrecisionVec3<float> c) {
    return precision_detail::sign3<false, false>({}, a, b, c);
}

}  // namespace bvh

#endif
