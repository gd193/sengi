#pragma once
#include "../../geometry/native/box_distance.h"
#include "../../geometry/native/scalars.h"
#include "../../geometry/native/cone_height.h"
#include "../../util/native/compensated.h"

namespace bvh {

CUDA_CALLABLE inline float robin_radius_sq(float h, float scale, float distance2) {
    const float gain = scale == INFINITY ? 1.0f : scale / (scale - h);
    return distance2 * gain * gain;
}

CUDA_CALLABLE inline float radius_bound_sq(float h, float mu, float distance2) {
    return robin_radius_sq(h, mu * distance2, distance2) * 0.999996f;
}

CUDA_CALLABLE inline float robin_far_endpoint(float near2, float far2) {
    return Fp32::max(near2, far2);
}

CUDA_CALLABLE inline FloatPair robin_far_endpoint(FloatPair, FloatPair far2) {
    return far2;
}

template <typename A, class Policy, class Geometry, class Core, class Coefficients>
CUDA_CALLABLE inline float flat_face_robin_leaf(const wp::vec3 &p, const Geometry &geometry,
    const Core &core, const Coefficients &coefficients, int offset, int count, float best) {
    for (int k = offset; k < offset + count; ++k) {
        const float packed_mu = coefficients.primitive_bounds[k][1];
        if (packed_mu == 0.0f)
            continue;
        const auto face = Policy::load(geometry, k);
        auto h = A::from_float(0.0f);
        if (packed_mu < INFINITY) {
            h = Policy::template height<A>(p, face, core, k);
            if (!wp::isfinite(round_value<Round::nearest>(h)))
                return quiet_nan();
            // For a fixed represented height h, the unconstrained
            // minimum squared objective is (27/4)h/mu. Thirty-two unit
            // roundoffs cover the scale, gap, approximate quotient and
            // products relative to the objective at the represented
            // scale. Directional products preserve the closed cap.
            const float floor = multiply_down(round_value<Round::down>(h), 6.75f * (1.0f - 0x1p-19f));
            if (floor > multiply_up(packed_mu, best))
                continue;
        }
        const auto near2 = Policy::closest_score(A{}, p, face);
        const float closest2 = round_value<Round::nearest>(near2);
        if (!wp::isfinite(closest2))
            return quiet_nan();
        // Gain is at least one, so even after output rounding the score
        // is floored at the projected distance used in this comparison.
        if (closest2 > best)
            continue;
        if (A::is_zero(h)) {
            best = closest2;
            continue;
        }
        const auto mu = A::from_float(packed_mu);
        const auto stationary = A::div(A::mul(A::from_float(3.0f), h), mu);
        // Height error propagates through the gap denominator of the objective.
        auto distance2 = near2;
        if (A::less(near2, stationary)) {
            const auto far2 = Policy::template farthest_score<A>(p, face);
            if (!A::less(far2, stationary)) {
                // At mu*d² = 3h the gain is 3/2.
                const auto score = A::mul(A::from_float(2.25f), stationary);
                best = wp::min(best, wp::max(closest2, round_value<Round::nearest>(score)));
                continue;
            }
            // The farthest vertex supplies the upper endpoint of the
            // feasible distance interval. In CFP32, keep that endpoint in
            // its own precision even if the rounded closest score is larger.
            distance2 = robin_far_endpoint(near2, far2);
        }
        const auto scale = A::mul(mu, distance2);
        const auto gap = A::sub(scale, h);
        if (!A::less(A::from_float(0.0f), gap))
            continue;
        const auto gain = A::div(scale, gap);
        const auto score = A::mul(distance2, A::mul(gain, gain));
        best = wp::min(best, wp::max(closest2, round_value<Round::nearest>(score)));
    }
    return best;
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
    // A farthest vertex provides a feasible witness. Its distance d is
    // at least sqrt(box2), and the height is at most d by Cauchy-Schwarz.
    // The slack covers rounding the normal, height, distance and mu*d²
    // in the leaf (within the finite normal range). Thus the ratio h/scale
    // is bounded above by slack/lower_scale. The gain decreases as
    // lower_scale increases, so round the scale and gap down and the
    // gain and score up. The expanded far2 bounds all distances in the
    // box, and the final factor covers rounding the leaf objective.
    constexpr float height_slack = 1.0f + 0x1p-19f;
    const float lower_scale = multiply_down(mu[0], sqrt_down(box2));
    if (lower_scale > height_slack) {
        const float gap = add_down(lower_scale, -height_slack);
        const float gain = divide_up(lower_scale, gap);
        const float witness2 = multiply_up(multiply_up(far2, gain), gain);
        best2 = wp::min(best2, multiply_up(witness2, 1.000008f));
    }
    return result(true, true);
}

} // namespace bvh
