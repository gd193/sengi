#pragma once

#include "double_word.h"

namespace bvh {

template <typename Scalar>
struct PrecisionVec2 {
    Scalar x, y;
};

template <typename Scalar>
struct PrecisionVec3 {
    Scalar x, y, z;
};

// Finite normal arithmetic with contraction allowed. For vector expressions
// P is the sum of absolute monomials, formed from exact differences where
// applicable. Below, u = 2^-24 and gamma(k) = ku/(1-ku). Contracting a
// multiply and add removes a rounding from the monomial path.
struct Fp32 {
    using value_type = float;

    static SENGI_PRECISION_INLINE float from_float(float x) { return x; }
    static SENGI_PRECISION_INLINE float normalize(float hi, float lo) {
        return hi + lo;
    }
    static SENGI_PRECISION_INLINE int sign(float x) { return compare(x, 0.0f); }
    static SENGI_PRECISION_INLINE int compare(float a, float b) {
        return precision_detail::compare(a, b);
    }
    static SENGI_PRECISION_INLINE bool less(float a, float b) { return a < b; }
    static SENGI_PRECISION_INLINE bool is_zero(float x) { return x == 0.0f; }
    static SENGI_PRECISION_INLINE float min(float a, float b) {
#if defined(__CUDACC__)
        return fminf(a, b);
#else
        return a < b ? a : b;
#endif
    }
    static SENGI_PRECISION_INLINE float max(float a, float b) {
#if defined(__CUDACC__)
        return fmaxf(a, b);
#else
        return a > b ? a : b;
#endif
    }

    // One rounding (relative error <= u) for each uncontracted operation.
    static SENGI_PRECISION_INLINE float add(float a, float b) { return a + b; }
    static SENGI_PRECISION_INLINE float sub(float a, float b) { return a - b; }
    static SENGI_PRECISION_INLINE float mul(float a, float b) { return a * b; }
    // CUDA fast math permits approximately two ulps for normal division
    // and square root. Pruning enclosures use the directed operations.
    static SENGI_PRECISION_INLINE float div(float a, float b) { return a / b; }
    static SENGI_PRECISION_INLINE float sqrt(float x) { return sqrtf(x); }

    static SENGI_PRECISION_INLINE float neg(float x) { return -x; }
    static SENGI_PRECISION_INLINE float madd(float a, float b, float c) {
        return fmaf(a, b, c);
    }

    // Maximum rounding depth 2, including when a product is contracted.
    static SENGI_PRECISION_INLINE float diff_of_products(float a, float b, float c, float d) {
        return sub(mul(a, b), mul(c, d));
    }
    static SENGI_PRECISION_INLINE float cross2(PrecisionVec2<float> a, PrecisionVec2<float> b) {
        // Subtract the second product's FMA residual so equal products
        // still cancel before the top-left test.
        const auto product = two_prod(a.y, b.x);
        return madd(a.x, b.y, -product.hi) - product.lo;
    }
    static SENGI_PRECISION_INLINE PrecisionVec3<float> cross3(
        PrecisionVec3<float> a, PrecisionVec3<float> b) {
        return {diff_of_products(a.y, b.z, a.z, b.y), diff_of_products(a.z, b.x, a.x, b.z),
                diff_of_products(a.x, b.y, a.y, b.x)};
    }

    // dot and squared length: gamma(dimension) P by serial FMA depth.
    static SENGI_PRECISION_INLINE float dot2(PrecisionVec2<float> a, PrecisionVec2<float> b) {
        return madd(a.y, b.y, mul(a.x, b.x));
    }
    static SENGI_PRECISION_INLINE float dot3(PrecisionVec3<float> a, PrecisionVec3<float> b) {
        return madd(a.z, b.z, madd(a.y, b.y, mul(a.x, b.x)));
    }
    static SENGI_PRECISION_INLINE float squared_length(PrecisionVec2<float> x) { return dot2(x, x); }
    static SENGI_PRECISION_INLINE float squared_length(PrecisionVec3<float> x) { return dot3(x, x); }

    // Each square includes two factors of the rounded coordinate difference.
    // The total depth gives gamma(dimension + 2) P.
    static SENGI_PRECISION_INLINE float squared_distance(PrecisionVec2<float> a, PrecisionVec2<float> b) {
        return squared_length(PrecisionVec2<float>{sub(a.x, b.x), sub(a.y, b.y)});
    }
    static SENGI_PRECISION_INLINE float squared_distance(PrecisionVec3<float> a, PrecisionVec3<float> b) {
        return squared_length(PrecisionVec3<float>{sub(a.x, b.x), sub(a.y, b.y), sub(a.z, b.z)});
    }

    // det3, orient2d and orient3d have maximum monomial rounding depths
    // 5, 4 and 8, respectively, and corresponding gamma(k) P bounds.
    static SENGI_PRECISION_INLINE float det3(
        PrecisionVec3<float> a, PrecisionVec3<float> b, PrecisionVec3<float> c) {
        return dot3(cross3(a, b), c);
    }
    static SENGI_PRECISION_INLINE float orient2d(
        PrecisionVec2<float> p, PrecisionVec2<float> a, PrecisionVec2<float> b) {
        return cross2({sub(a.x, p.x), sub(a.y, p.y)}, {sub(b.x, p.x), sub(b.y, p.y)});
    }
    static SENGI_PRECISION_INLINE float orient3d(
        PrecisionVec3<float> p, PrecisionVec3<float> a, PrecisionVec3<float> b, PrecisionVec3<float> c) {
        return det3({sub(a.x, p.x), sub(a.y, p.y), sub(a.z, p.z)},
                    {sub(b.x, p.x), sub(b.y, p.y), sub(b.z, p.z)},
                    {sub(c.x, p.x), sub(c.y, p.y), sub(c.z, p.z)});
    }

    // Serial sum: gamma(n-1) P, with n*u < 1 and n >= 2. Empty and
    // singleton sums are exact. A fixed-size caller may supply n as a constant.
    static SENGI_PRECISION_INLINE float sum(const float* terms, int n) {
        if (n == 0)
            return 0.0f;
        float result = terms[0];
        for (int i = 1; i < n; ++i)
            result = add(result, terms[i]);
        return result;
    }
};

namespace precision_detail {

// Ogita, Rump and Oishi (2005), Dot2 (Algorithm 5.3). The first word
// accumulates heads, while the second collects product and summation tails.
SENGI_PRECISION_INLINE FloatPair accumulate(FloatPair sum, FloatPair term) {
    const auto head = two_sum(sum.hi, term.hi);
    return {head.hi, ::bvh::precision_detail::fadd_rn(sum.lo, ::bvh::precision_detail::fadd_rn(term.lo, head.lo))};
}

SENGI_PRECISION_INLINE FloatPair square(FloatPair x) {
    const auto head = two_prod(x.hi, x.hi);
    const float twice_high = ::bvh::precision_detail::fadd_rn(x.hi, x.hi);
    // Relative to (hi+lo)^2, omitting lo^2 costs at most u^2 |hi|^2.
    // Rounding the cross correction costs another <= 3u^2 |hi|^2.
    return {head.hi, ::bvh::precision_detail::fmaf_rn(twice_high, x.lo, head.lo)};
}

}  // namespace precision_detail

struct Cfp32 {
    using value_type = FloatPair;

    // Exact construction, normalization and ordering on the EFT domain.
    static SENGI_PRECISION_INLINE FloatPair from_float(float x) { return as_pair(x); }
    static SENGI_PRECISION_INLINE FloatPair normalize(float hi, float lo) { return two_sum(hi, lo); }
    static SENGI_PRECISION_INLINE int sign(FloatPair x) { return Fp32::sign(x.hi); }
    static SENGI_PRECISION_INLINE int compare(FloatPair a, float b) { return compare(a, as_pair(b)); }
    static SENGI_PRECISION_INLINE int compare(FloatPair a, FloatPair b) {
        return precision_detail::compare(a, b);
    }
    static SENGI_PRECISION_INLINE bool less(FloatPair a, FloatPair b) {
        return a.hi == b.hi ? a.lo < b.lo : a.hi < b.hi;
    }
    static SENGI_PRECISION_INLINE bool is_zero(FloatPair x) { return Fp32::is_zero(x.hi); }
    static SENGI_PRECISION_INLINE FloatPair min(FloatPair a, FloatPair b) { return less(a, b) ? a : b; }
    static SENGI_PRECISION_INLINE FloatPair max(FloatPair a, FloatPair b) { return less(b, a) ? a : b; }

    // Range and relative error of these scalar operations are documented in
    // double_word.h. Negation of both words preserves pair normalization.
    static SENGI_PRECISION_INLINE FloatPair add(FloatPair a, float b) { return precision_detail::add(a, b); }
    static SENGI_PRECISION_INLINE FloatPair add(FloatPair a, FloatPair b) { return precision_detail::add(a, b); }
    static SENGI_PRECISION_INLINE FloatPair sub(FloatPair a, FloatPair b) { return add(a, {-b.hi, -b.lo}); }
    static SENGI_PRECISION_INLINE FloatPair mul(FloatPair a, float b) { return precision_detail::mul(a, b); }
    static SENGI_PRECISION_INLINE FloatPair mul(FloatPair a, FloatPair b) { return precision_detail::mul(a, b); }
    static SENGI_PRECISION_INLINE FloatPair div(FloatPair a, float b) { return precision_detail::div(a, b); }
    static SENGI_PRECISION_INLINE FloatPair div(FloatPair a, FloatPair b) { return precision_detail::div(a, b); }
    static SENGI_PRECISION_INLINE float sqrt(float x) { return precision_detail::fsqrt_rn(x); }
    static SENGI_PRECISION_INLINE FloatPair sqrt(FloatPair x) { return precision_detail::sqrt(x); }

    static SENGI_PRECISION_INLINE FloatPair neg(FloatPair x) { return {-x.hi, -x.lo}; }
    // One DW product followed by one DW sum. Absolute error < 9u^2
    // times |a*b| + |c|, including when the terms cancel.
    static SENGI_PRECISION_INLINE FloatPair madd(FloatPair a, FloatPair b, FloatPair c) {
        return add(mul(a, b), c);
    }

    // Composition on the absolute monomial mass: < 14u^2 P for dot2,
    // < 18u^2 P for dot3, and < 9u^2 P per cross product component.
    static SENGI_PRECISION_INLINE FloatPair dot2(PrecisionVec2<FloatPair> a, PrecisionVec2<FloatPair> b) {
        return madd(a.y, b.y, mul(a.x, b.x));
    }
    static SENGI_PRECISION_INLINE FloatPair dot3(PrecisionVec3<FloatPair> a, PrecisionVec3<FloatPair> b) {
        return madd(a.z, b.z, madd(a.y, b.y, mul(a.x, b.x)));
    }
    static SENGI_PRECISION_INLINE FloatPair diff_of_products(FloatPair a, FloatPair b,
                                                             FloatPair c, FloatPair d) {
        return sub(mul(a, b), mul(c, d));
    }
    static SENGI_PRECISION_INLINE FloatPair cross2(PrecisionVec2<FloatPair> a,
                                                  PrecisionVec2<FloatPair> b) {
        return diff_of_products(a.x, b.y, a.y, b.x);
    }
    static SENGI_PRECISION_INLINE PrecisionVec3<FloatPair> cross3(PrecisionVec3<FloatPair> a,
                                                                 PrecisionVec3<FloatPair> b) {
        return {diff_of_products(a.y, b.z, a.z, b.y), diff_of_products(a.z, b.x, a.x, b.z),
                diff_of_products(a.x, b.y, a.y, b.x)};
    }

    // Ogita et al., Eq. 5.4. The residual DAG has depth at most n and its
    // absolute input mass is <= [u + (1+u)gamma(n-1)] P. The normalization
    // is exact. This gives < 5u^2 P and < 10u^2 P for n = 2 and 3.
    static SENGI_PRECISION_INLINE FloatPair dot2(PrecisionVec2<float> a, PrecisionVec2<float> b) {
        const auto sum = precision_detail::accumulate(two_prod(a.x, b.x), two_prod(a.y, b.y));
        return normalize(sum.hi, sum.lo);
    }
    static SENGI_PRECISION_INLINE FloatPair dot3(PrecisionVec3<float> a, PrecisionVec3<float> b) {
        const auto first = precision_detail::accumulate(two_prod(a.x, b.x), two_prod(a.y, b.y));
        const auto sum = precision_detail::accumulate(first, two_prod(a.z, b.z));
        return normalize(sum.hi, sum.lo);
    }

    // A signed two-product dot, with < 5u^2 P per cross component.
    static SENGI_PRECISION_INLINE FloatPair diff_of_products(float a, float b, float c, float d) {
        const auto first = two_prod(a, b);
        const auto second = two_prod(c, d);
        const auto head = two_diff(first.hi, second.hi);
        // Group the product tails together so swapping the products
        // reverses both words (up to signed zero).
        return normalize(head.hi, ::bvh::precision_detail::fadd_rn(head.lo, ::bvh::precision_detail::fsub_rn(first.lo, second.lo)));
    }
    static SENGI_PRECISION_INLINE FloatPair cross2(PrecisionVec2<float> a, PrecisionVec2<float> b) {
        return diff_of_products(a.x, b.y, a.y, b.x);
    }
    static SENGI_PRECISION_INLINE PrecisionVec3<FloatPair> cross3(
        PrecisionVec3<float> a, PrecisionVec3<float> b) {
        return {diff_of_products(a.y, b.z, a.z, b.y), diff_of_products(a.z, b.x, a.x, b.z),
                diff_of_products(a.x, b.y, a.y, b.x)};
    }

    static SENGI_PRECISION_INLINE FloatPair squared_length(PrecisionVec2<float> x) { return dot2(x, x); }
    static SENGI_PRECISION_INLINE FloatPair squared_length(PrecisionVec3<float> x) { return dot3(x, x); }

    // The square corrections introduce at most 4u^2*sum(hi^2) error.
    // Their absolute mass is <= (3u+3u^2)*sum(hi^2), and the head
    // summation tails add <= (1+u)gamma(n-1)*sum(hi^2) (Ogita Lemma 4.2).
    // For n=2 and n=3 this gives < 13u^2 P and < 20u^2 P respectively,
    // using sum(hi^2) <= (1+u)^2 P and correction depth <= n.
    static SENGI_PRECISION_INLINE FloatPair squared_distance(PrecisionVec2<float> a, PrecisionVec2<float> b) {
        const auto x = precision_detail::square(two_diff(a.x, b.x));
        const auto y = precision_detail::square(two_diff(a.y, b.y));
        const auto sum = precision_detail::accumulate(x, y);
        return normalize(sum.hi, sum.lo);
    }
    static SENGI_PRECISION_INLINE FloatPair squared_distance(PrecisionVec3<float> a, PrecisionVec3<float> b) {
        const auto x = precision_detail::square(two_diff(a.x, b.x));
        const auto y = precision_detail::square(two_diff(a.y, b.y));
        const auto z = precision_detail::square(two_diff(a.z, b.z));
        const auto sum = precision_detail::accumulate(precision_detail::accumulate(x, y), z);
        return normalize(sum.hi, sum.lo);
    }

    // With B = 3u^2 + 13u^3, composition on the permanent gives
    // (1+5u^2)(1+2u^2)(1+B)^2 - 1 < 16u^2 for this determinant.
    static SENGI_PRECISION_INLINE FloatPair det3(
        PrecisionVec3<float> a, PrecisionVec3<float> b, PrecisionVec3<float> c) {
        const auto minors = cross3(a, b);
        return add(add(mul(minors.x, c.x), mul(minors.y, c.y)), mul(minors.z, c.z));
    }

    // Exact coordinate differences. Composed bound (1+5u^2)(1+B)-1 < 9u^2.
    static SENGI_PRECISION_INLINE FloatPair orient2d(
        PrecisionVec2<float> p, PrecisionVec2<float> a, PrecisionVec2<float> b) {
        return sub(mul(two_diff(a.x, p.x), two_diff(b.y, p.y)),
                   mul(two_diff(a.y, p.y), two_diff(b.x, p.x)));
    }
    // Composed bound (1+5u^2)^2(1+B)^3-1 < 21u^2.
    static SENGI_PRECISION_INLINE FloatPair orient3d(
        PrecisionVec3<float> p, PrecisionVec3<float> a, PrecisionVec3<float> b, PrecisionVec3<float> c) {
        const PrecisionVec3<FloatPair> x{two_diff(a.x, p.x), two_diff(a.y, p.y), two_diff(a.z, p.z)};
        const PrecisionVec3<FloatPair> y{two_diff(b.x, p.x), two_diff(b.y, p.y), two_diff(b.z, p.z)};
        const PrecisionVec3<FloatPair> z{two_diff(c.x, p.x), two_diff(c.y, p.y), two_diff(c.z, p.z)};
        const auto mx = sub(mul(x.y, y.z), mul(x.z, y.y));
        const auto my = sub(mul(x.z, y.x), mul(x.x, y.z));
        const auto mz = sub(mul(x.x, y.y), mul(x.y, y.x));
        return add(add(mul(mx, z.x), mul(my, z.y)), mul(mz, z.z));
    }

    // Sum2 (Ogita et al., Algorithm 4.4 and Proposition 4.5):
    // gamma(n-2) gamma(n-1) P for n >= 2 and n*u < 1.
    static SENGI_PRECISION_INLINE FloatPair sum(const float* terms, int n) {
        if (n < 2)
            return from_float(n == 0 ? 0.0f : terms[0]);
        auto sum = two_sum(terms[0], terms[1]);
        if (n == 2)
            return sum;
        for (int i = 2; i < n; ++i) {
            const auto term = two_sum(sum.hi, terms[i]);
            sum = {term.hi, ::bvh::precision_detail::fadd_rn(sum.lo, term.lo)};
        }
        return normalize(sum.hi, sum.lo);
    }
};

// Lift stored coordinates exactly and use the selected policy from the
// first difference onward. Vector components have the scalar operation bounds.
template <typename A, typename Vector>
SENGI_PRECISION_INLINE auto lift2(const Vector &v) {
    using V = typename A::value_type;
    return PrecisionVec2<V>{A::from_float(v[0]), A::from_float(v[1])};
}

template <typename A, typename Vector>
SENGI_PRECISION_INLINE auto lift3(const Vector &v) {
    using V = typename A::value_type;
    return PrecisionVec3<V>{A::from_float(v[0]), A::from_float(v[1]), A::from_float(v[2])};
}

template <typename A, typename V>
SENGI_PRECISION_INLINE PrecisionVec2<V> vector_sub(PrecisionVec2<V> a, PrecisionVec2<V> b) {
    return {A::sub(a.x, b.x), A::sub(a.y, b.y)};
}

template <typename A, typename V>
SENGI_PRECISION_INLINE PrecisionVec3<V> vector_sub(PrecisionVec3<V> a, PrecisionVec3<V> b) {
    return {A::sub(a.x, b.x), A::sub(a.y, b.y), A::sub(a.z, b.z)};
}

template <typename A, typename V>
SENGI_PRECISION_INLINE PrecisionVec2<V> vector_madd(V t, PrecisionVec2<V> v, PrecisionVec2<V> p) {
    return {A::madd(t, v.x, p.x), A::madd(t, v.y, p.y)};
}

template <typename A, typename V>
SENGI_PRECISION_INLINE PrecisionVec3<V> vector_madd(V t, PrecisionVec3<V> v, PrecisionVec3<V> p) {
    return {A::madd(t, v.x, p.x), A::madd(t, v.y, p.y), A::madd(t, v.z, p.z)};
}

template <typename Vector, typename V>
SENGI_PRECISION_INLINE Vector round_vector(PrecisionVec2<V> v) {
    return Vector(round_value<Round::nearest>(v.x), round_value<Round::nearest>(v.y));
}

template <typename Vector, typename V>
SENGI_PRECISION_INLINE Vector round_vector(PrecisionVec3<V> v) {
    return Vector(round_value<Round::nearest>(v.x), round_value<Round::nearest>(v.y),
                  round_value<Round::nearest>(v.z));
}

template <typename A, typename V>
SENGI_PRECISION_INLINE V abs_value(V x) { return A::less(x, A::from_float(0.0f)) ? A::neg(x) : x; }

SENGI_PRECISION_INLINE float rounded_sqrt(Fp32, float x) {
    return Fp32::sqrt(x);
}

SENGI_PRECISION_INLINE float rounded_sqrt(Cfp32, float x) {
    // A binary32 radicand needs only the RN head of the compensated root.
    return Cfp32::sqrt(x);
}

template <typename A, unsigned D, template <unsigned, typename> class Vector>
SENGI_PRECISION_INLINE float rounded_squared_distance(const Vector<D, float> &a,
                                                       const Vector<D, float> &b) {
    // Match the directed box circuit's order in 3D (y, x, z). In FP32
    // monotonicity at each rounding point puts this score above the
    // directed box score. In CFP32, the <20u² relative error on a positive
    // sum of squares is below half the smallest adjacent output spacing.
    if constexpr (D == 2)
        return round_value<Round::nearest>(A::squared_distance(lift2<Fp32>(a), lift2<Fp32>(b)));
    else
        return round_value<Round::nearest>(A::squared_distance(
            PrecisionVec3<float>{a[1], a[0], a[2]}, PrecisionVec3<float>{b[1], b[0], b[2]}));
}

// Signed squared-distance comparison. Errors are bounded on
// P = |x|^2 + |y|^2 + r^2 by gamma(4) or 20u^2, plus the input errors.
template <typename A, typename V>
SENGI_PRECISION_INLINE V squared_radius_gap(PrecisionVec2<V> p, V r) {
    return A::sub(A::dot2(p, p), A::mul(r, r));
}

// The discriminant of |offset + t*direction|² = r². For represented
// inputs, the absolute error is bounded by gamma(6) or 32u² times the
// sum of the positive radius term and squared cross permanent.
template <typename A, typename V>
SENGI_PRECISION_INLINE V line_radius_discriminant(PrecisionVec2<V> offset,
                                                   PrecisionVec2<V> direction, V r) {
    const auto normal = A::cross2(offset, direction);
    return A::diff_of_products(A::mul(r, r), A::dot2(direction, direction), normal, normal);
}

// A normal power of two that moves a finite magnitude toward [1, 2).
// The same scaling is exact for all normal results in either policy.
SENGI_PRECISION_INLINE float normalizing_scale(float magnitude) {
#if defined(__CUDACC__)
    const auto bits = __float_as_uint(magnitude);
#else
    const auto bits = __builtin_bit_cast(unsigned int, magnitude);
#endif
    const int exponent = int((bits & 0x7fffffffu) >> 23) - 127;
    const int clamped = exponent < -126 ? -126 : exponent > 126 ? 126 : exponent;
    const auto scale_bits = static_cast<unsigned int>(127 - clamped) << 23;
#if defined(__CUDACC__)
    return __uint_as_float(scale_bits);
#else
    return __builtin_bit_cast(float, scale_bits);
#endif
}

template <typename A, typename V>
SENGI_PRECISION_INLINE PrecisionVec2<V> vector_scale(PrecisionVec2<V> p, V scale) {
    return {A::mul(p.x, scale), A::mul(p.y, scale)};
}

template <typename A, typename V>
SENGI_PRECISION_INLINE PrecisionVec3<V> vector_scale(PrecisionVec3<V> p, V scale) {
    return {A::mul(p.x, scale), A::mul(p.y, scale), A::mul(p.z, scale)};
}

SENGI_PRECISION_INLINE float add_down(float a, float b) { return precision_detail::fadd_rd(a, b); }
SENGI_PRECISION_INLINE float add_up(float a, float b) { return precision_detail::fadd_ru(a, b); }

// Directed products of nonnegative inputs used for score comparisons.
SENGI_PRECISION_INLINE float multiply_down(float a, float b) { return precision_detail::fmul_rd(a, b); }
SENGI_PRECISION_INLINE float multiply_up(float a, float b) { return precision_detail::fmul_ru(a, b); }

// Upper quotient for nonnegative bounds and a positive divisor.
SENGI_PRECISION_INLINE float divide_up(float a, float b) { return precision_detail::fdiv_ru(a, b); }

// atan2 is evaluated in binary32 after rounding both inputs. In normal
// range its angular input error is <= 2u radians, plus the atan2f error.
template <typename V>
SENGI_PRECISION_INLINE float rounded_angle(V opposite, V adjacent) {
    return atan2f(round_value<Round::nearest>(opposite), round_value<Round::nearest>(adjacent));
}

// The transcendental evaluation is binary32. Compose its implementation
// error with the rounding of the selected exponent and scale. Split large
// exponents so intermediate exp does not overflow a representable product.
template <typename A, typename V>
SENGI_PRECISION_INLINE float rounded_scaled_exp(V scale, V exponent) {
    const float power = round_value<Round::nearest>(exponent);
    if (power > 192.0f)
        return INFINITY;
    if (power > 80.0f) {
        const auto piece = A::from_float(expf(precision_detail::fdiv_rn(power, 3.0f)));
        return round_value<Round::nearest>(A::mul(A::mul(A::mul(scale, piece), piece), piece));
    }
    return round_value<Round::nearest>(A::mul(scale, A::from_float(expf(power))));
}

}  // namespace bvh
