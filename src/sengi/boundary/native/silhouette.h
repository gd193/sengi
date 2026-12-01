#pragma once
#include "../../geometry/native/cone_height.h"

namespace bvh {

template <typename Lower, typename Upper, typename Angles, typename Axes, typename Radii>
CUDA_CALLABLE inline bool
cone_may_have_silhouette(const wp::vec3 &p, int node, const Lower &node_lower,
                         const Upper &node_upper, const Angles &node_cone_sin_cos,
                         const Axes &node_cone_axis, const Radii &node_cone_radius) {
    const wp::vec2 angles = node_cone_sin_cos[node];
    if (angles[0] < 0.0f)
        return false;
    if (angles[1] <= 0.0f)
        return true;
    const wp::vec3 lower = node_lower[node];
    const wp::vec3 upper = node_upper[node];
    const float height = cone_height(lower - p, upper - p, 0.5f * (upper - lower),
                                     node_cone_axis[node], angles, node_cone_radius[node]);
    return !(height > 0.0f);
}

struct IndexedConeGeometry {
    template <class Feature>
    CUDA_CALLABLE static inline wp::vec2 angles(const Feature &feature, int node) {
        return feature.node_cone_sin_cos[node];
    }

    template <class Feature>
    CUDA_CALLABLE static inline wp::vec3 axis(const Feature &feature, int node) {
        return feature.node_cone_axis[node];
    }

    template <class Feature>
    CUDA_CALLABLE static inline float radius(const Feature &feature, int node) {
        return feature.node_cone_radius[node];
    }
};

} // namespace bvh
