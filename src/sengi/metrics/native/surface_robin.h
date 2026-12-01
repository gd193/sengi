#pragma once
#include "../../geometry/native/box_distance.h"
#include "../../geometry/native/scalars.h"
#include "../../geometry/native/cone_height.h"

namespace bvh {

CUDA_CALLABLE inline float robin_radius_sq(float h, float scale, float distance2) {
    const float gain = scale == INFINITY ? 1.0f : scale / (scale - h);
    return distance2 * gain * gain;
}

CUDA_CALLABLE inline float radius_bound_sq(float h, float mu, float distance2) {
    return robin_radius_sq(h, mu * distance2, distance2) * 0.999996f;
}

CUDA_CALLABLE inline float robin_distance2(float h, float mu, float near2, float far2) {
    const float stationary_scale = 3.0f * h;
    if (stationary_scale <= mu * near2)
        return near2;
    if (stationary_scale >= mu * far2)
        return far2;
    return stationary_scale / mu;
}

// Integrate dR/dh = R/(scale-h) on the height interval. The margin
// bounds the denominator along the clamped minimizers; evaluating at
// the central minimizer and the upper height bounds R throughout.
CUDA_CALLABLE inline bool robin_height_accurate(float distance2, float scale, float upper_h,
                                               float margin, float error,
                                               const wp::vec3 &p, const wp::vec3 &a) {
    const auto magnitude = wp::max(wp::abs(p), wp::abs(a));
    const float tolerance = 0x1p-24f * wp::max(magnitude[0], wp::max(magnitude[1], magnitude[2]));
    const float budget = (margin * tolerance) * (scale - upper_h);
    const float uncertainty = scale * error;
    return budget >= 0x1p-63f && budget <= 0x1p63f &&
           (distance2 * uncertainty) * uncertainty <= budget * budget;
}

template <class Policy, class Face>
#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
float refine_robin_witness(wp::vec3 p, Face face, float mu, float upper_h,
                           float closest2, float farthest2, float best2) {
    // Allow for rounding in the binary32 vertex score and coefficient product.
    // This lower bound only decides whether the far endpoint needs evaluation.
    const float far_scale_lo = (mu * farthest2) * (1.0f - 0x1p-20f);
    double relative_error = 0x1p-28;
    if (far_scale_lo <= 3.0f * upper_h) {
        // A far-clamped radius amplifies height error by the inverse square
        // of the relative denominator. Reserve that factor in the determinant
        // budget down to the accuracy of the exact accumulator.
        const float gap = wp::max(0.0f, far_scale_lo - upper_h);
        const float fraction = far_scale_lo > 0.0f ? gap / far_scale_lo : 0.0f;
        relative_error = double(wp::max(0x1p-44f, (0x1p-28f * fraction) * fraction));
    }
    const double h = Policy::refine_height(p, face, relative_error);
    double distance2 = wp::max(double(closest2), h * h);
    double scale = double(mu) * distance2;
    const double stationary_scale = 3.0 * h;
    if (stationary_scale > scale) {
        if (stationary_scale >= far_scale_lo) {
            distance2 = Policy::template farthest_score<double>(p, face);
            scale = double(mu) * distance2;
            if (scale <= h)
                return best2;
        } else {
            scale = far_scale_lo;
        }
        if (stationary_scale < scale) {
            // At the stationary distance, the gain is exactly 3/2.
            const double numerator = 6.75 * h;
            return numerator < double(best2) * mu ? float(numerator / mu) : best2;
        }
    }
    if (h == 0.0)
        return wp::min(best2, float(distance2));
    const double gap = scale - h;
    const double denominator = gap * gap;
    const double numerator = (distance2 * scale) * scale;
    // Compare in squared-score units before paying for division or rounding.
    return numerator < double(best2) * denominator ? float(numerator / denominator) : best2;
}

template <class Policy, class Geometry, class Core, class Coefficients>
CUDA_CALLABLE inline float flat_face_robin_leaf(const wp::vec3 &p, const Geometry &geometry, const Core &core,
                                      const Coefficients &coefficients, int offset, int count,
                                      float best) {
    const auto &primitive_bounds = coefficients.primitive_bounds;
    float best2 = best;
    bool failed = false;
    for (int k = offset; k < offset + count; ++k) {
        const float mu = primitive_bounds[k][1];
        if (mu == 0.0f)
            continue;
        const auto face = Policy::load(geometry, k);
        const wp::vec3 a = Policy::anchor(face);
        float h = 0.0f, lower_h = 0.0f, error = 0.0f, witness_error = 0.0f;
        float closest2 = INFINITY, farthest2 = INFINITY;
        if (mu < INFINITY) {
            const wp::vec3 normal = Policy::normal(core, k);
            const wp::vec3 view = p - a;
            // Boundary metadata packs a unit normal from the original corners.
            h = wp::abs(wp::dot(view, normal));
            if (!(h < INFINITY)) {
                failed = true;
                break;
            }
            const auto absolute_view = wp::abs(view);
            error = 4.0e-6f * (absolute_view[0] + absolute_view[1] + absolute_view[2]);
            lower_h = wp::max(0.0f, h - error);
            if (lower_h * lower_h > best2 || 6.75f * lower_h * 0.999996f > mu * best2)
                continue;
            bool stationary = false;
            if (lower_h > 0.0f && mu * h < 3.0f) {
                const wp::vec2 distances = Policy::vertex_distances(p, view, face);
                farthest2 = distances[1];
                if (farthest2 < INFINITY) {
                    const float scale = mu * farthest2;
                    if (scale <= lower_h)
                        continue;
                    const float scaled_stationary_lo = 3.0f * lower_h;
                    if (scaled_stationary_lo >= scale * 1.000004f) {
                        closest2 = farthest2;
                    } else if (mu * distances[0] * 1.000004f <= scaled_stationary_lo &&
                               3.0f * (h + error) <= scale * 0.999996f) {
                        // Any lower endpoint below the stationary point gives the same minimum.
                        closest2 = distances[0];
                        stationary = true;
                    }
                }
            }
            // Six binary32 unit roundoffs cover the normal, difference and dot errors.
            witness_error = 0x1.8p-22f * wp::dot(absolute_view, wp::abs(normal));
            // The stationary squared radius is linear in height. Eight unit
            // roundoffs of height error contribute at most four to first
            // order after the square root.
            if (stationary && witness_error <= 0x1p-21f * h) {
                best2 = wp::min(best2, 6.75f * h / mu);
                continue;
            }
        }
        if (closest2 == INFINITY)
            closest2 = Policy::closest_score(p, face);
        if (!(closest2 < INFINITY)) {
            failed = true;
            break;
        }
        if (closest2 > best2)
            continue;
        if (mu == INFINITY) {
            best2 = closest2;
            continue;
        }

        const float upper_h = h + error;
        if (farthest2 == INFINITY && 3.0f * upper_h > mu * closest2) {
            farthest2 = Policy::farthest_score(p, face);
            if (!(farthest2 < INFINITY)) {
                failed = true;
                break;
            }
        }
        const float distance2 = robin_distance2(h, mu, closest2, farthest2);
        const float scale = mu * distance2;
        const float witness_hi = h + witness_error;
        if (h > witness_error && closest2 > 0.0f && scale > 2.000004f * witness_hi) {
            // With h/scale below 1/2, relative distance and objective rounding
            // are bounded even at a clamped endpoint. Charge cancellation in
            // the packed height against the input-scale error allowance.
            const float margin = (wp::max(mu * closest2, scale - 3.0f * witness_error) - witness_hi)
                                 - 0x1p-20f * scale;
            if (robin_height_accurate(distance2, scale, witness_hi, margin, witness_error, p, a)) {
                const float radius2 = robin_radius_sq(h, scale, distance2);
                best2 = wp::min(best2, wp::max(closest2, radius2));
                continue;
            }
        }

        const float distance_lo = robin_distance2(lower_h, mu, closest2, farthest2);
        const float scale_lo = mu * distance_lo;
        if (scale_lo > lower_h && radius_bound_sq(lower_h, mu, distance_lo) > best2)
            continue;
        best2 = refine_robin_witness<Policy>(p, face, mu, upper_h, closest2, farthest2, best2);
    }
    return failed ? quiet_nan() : best2;
}

template <class Cone, class Feature, class Meta>
CUDA_CALLABLE inline void surface_robin_node(const wp::vec3 &p, const Feature &feature, const Meta &meta,
                                     int node, const wp::vec3 &lower, const wp::vec3 &upper,
                                     float best, float &score, float &bound, bool &skip,
                                     bool &accepted) {
    const auto &node_robin_bounds = meta.node_bounds;
    float best2 = best;

    const float box2 = conservative_box_score(p, lower, upper);
    float priority = box2;
    const auto result = [&](bool take, bool omit) {
        score = priority;
        bound = best2;
        accepted = take;
        skip = omit;
    };
    if (box2 > best2)
        return result(false, false);
    const wp::vec2 mu = node_robin_bounds[node];
    if (mu[0] == INFINITY)
        return result(true, true);
    const wp::vec2 sc = Cone::angles(feature, node);
    if (sc[0] < 0.0f)
        return result(mu[1] > 0.0f, true);
    if (sc[1] <= 0.0f)
        return result(true, false);
    const wp::vec3 relative_lower = lower - p;
    const wp::vec3 relative_upper = upper - p;
    const float h_min = cone_height(relative_lower, relative_upper, 0.5f * (upper - lower),
                                         Cone::axis(feature, node), sc, Cone::radius(feature, node));
    if (!(h_min > 0.0f) || !(h_min < INFINITY))
        return result(true, false);
    if (mu[1] == 0.0f)
        return result(false, false);
    const wp::vec3 far = wp::max(wp::abs(relative_lower), wp::abs(relative_upper));
    const float far2 = wp::dot(far, far) * 1.000002f;
    const float scale = mu[1] * far2;
    if (scale <= h_min)
        return result(false, false);
    const float distance2 = wp::clamp(3.0f * (h_min / mu[1]), box2, far2);
    const float optimal_scale = mu[1] * distance2;
    if (optimal_scale > h_min && optimal_scale < INFINITY) {
        priority = radius_bound_sq(h_min, mu[1], distance2);
        if (priority > best2)
            return result(false, false);
    }
    const float upper_scale = mu[0] * wp::sqrt(box2);
    if (upper_scale > 1.0f) {
        const float denominator =
            upper_scale == INFINITY ? 1.0f : (upper_scale - 1.0f) / upper_scale;
        best2 = wp::min(best2, far2 / (denominator * denominator) * 1.000008f);
    }
    return result(true, true);
}

} // namespace bvh
