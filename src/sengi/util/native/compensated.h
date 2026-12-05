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

// Finite inputs and intermediates in the normal rounding model. For vector
// expressions P is the sum of absolute monomials, formed from exact
// differences where applicable. Below, u = 2^-24 and gamma(k) = ku/(1-ku).
struct Fp32 {
    using value_type = float;

    static SENGI_PRECISION_INLINE float from_float(float x) { return x; }
    static SENGI_PRECISION_INLINE float normalize(float hi, float lo) {
        return ::bvh::precision_detail::fadd_rn(hi, lo);
    }
    static SENGI_PRECISION_INLINE int sign(float x) { return compare(x, 0.0f); }
    static SENGI_PRECISION_INLINE int compare(float a, float b) {
        return precision_detail::compare(a, b);
    }

    // One RN operation each (relative error <= u for a normal result).
    static SENGI_PRECISION_INLINE float add(float a, float b) { return ::bvh::precision_detail::fadd_rn(a, b); }
    static SENGI_PRECISION_INLINE float sub(float a, float b) { return ::bvh::precision_detail::fsub_rn(a, b); }
    static SENGI_PRECISION_INLINE float mul(float a, float b) { return ::bvh::precision_detail::fmul_rn(a, b); }
    static SENGI_PRECISION_INLINE float div(float a, float b) { return ::bvh::precision_detail::fdiv_rn(a, b); }
    static SENGI_PRECISION_INLINE float sqrt(float x) { return ::bvh::precision_detail::fsqrt_rn(x); }

    // Separate products preserve antisymmetry. Maximum rounding depth 2.
    static SENGI_PRECISION_INLINE float diff_of_products(float a, float b, float c, float d) {
        return sub(mul(a, b), mul(c, d));
    }
    static SENGI_PRECISION_INLINE float cross2(PrecisionVec2<float> a, PrecisionVec2<float> b) {
        return diff_of_products(a.x, b.y, a.y, b.x);
    }
    static SENGI_PRECISION_INLINE PrecisionVec3<float> cross3(
        PrecisionVec3<float> a, PrecisionVec3<float> b) {
        return {diff_of_products(a.y, b.z, a.z, b.y), diff_of_products(a.z, b.x, a.x, b.z),
                diff_of_products(a.x, b.y, a.y, b.x)};
    }

    // dot and squared length: gamma(dimension) P by serial FMA depth.
    static SENGI_PRECISION_INLINE float dot2(PrecisionVec2<float> a, PrecisionVec2<float> b) {
        return ::bvh::precision_detail::fmaf_rn(a.y, b.y, mul(a.x, b.x));
    }
    static SENGI_PRECISION_INLINE float dot3(PrecisionVec3<float> a, PrecisionVec3<float> b) {
        return ::bvh::precision_detail::fmaf_rn(a.z, b.z, ::bvh::precision_detail::fmaf_rn(a.y, b.y, mul(a.x, b.x)));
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

    // Range and relative error of these scalar operations are documented in
    // double_word.h. Negation of both words preserves pair normalization.
    static SENGI_PRECISION_INLINE FloatPair add(FloatPair a, float b) { return precision_detail::add(a, b); }
    static SENGI_PRECISION_INLINE FloatPair add(FloatPair a, FloatPair b) { return precision_detail::add(a, b); }
    static SENGI_PRECISION_INLINE FloatPair sub(FloatPair a, FloatPair b) { return add(a, {-b.hi, -b.lo}); }
    static SENGI_PRECISION_INLINE FloatPair mul(FloatPair a, float b) { return precision_detail::mul(a, b); }
    static SENGI_PRECISION_INLINE FloatPair mul(FloatPair a, FloatPair b) { return precision_detail::mul(a, b); }
    static SENGI_PRECISION_INLINE FloatPair div(FloatPair a, float b) { return precision_detail::div(a, b); }
    static SENGI_PRECISION_INLINE FloatPair div(FloatPair a, FloatPair b) { return precision_detail::div(a, b); }
    static SENGI_PRECISION_INLINE FloatPair sqrt(FloatPair x) { return precision_detail::sqrt(x); }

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

}  // namespace bvh
