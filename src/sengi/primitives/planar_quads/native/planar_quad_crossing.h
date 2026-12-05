#pragma once
#include "planar_quad.h"
#include "../../../geometry/native/polygon_crossing.h"

namespace bvh {

template <typename A, typename Ray>
CUDA_CALLABLE inline wp::vec2 planar_quad_crossing(const Ray &ray, const PlanarQuad &face,
                                                  float lo, float hi, bool half_open, bool store_times) {
    return polygon_crossing<A>(ray, {face.a, face.b, face.c, face.d}, lo, hi, half_open, store_times);
}

template <typename A, typename Core>
CUDA_CALLABLE inline int classify_planar_quad(const wp::vec3 &point, const Core &meta, int slot) {
    const int first = 4 * slot;
    const auto &v = meta.vertices;
    return classify_planar_polygon<A>(point, {v[meta.indices[first]], v[meta.indices[first + 1]],
                                            v[meta.indices[first + 2]], v[meta.indices[first + 3]]});
}

} // namespace bvh
