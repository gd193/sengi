#pragma once
#include "../../../geometry/native/polygon_crossing.h"

namespace bvh {

template <typename A, class Meta>
CUDA_CALLABLE inline int classify_triangle(const wp::vec3 &point, const Meta &meta, int slot) {
    const int first = 3 * slot;
    const auto &vertices = meta.vertices;
    return classify_planar_polygon<A>(point, {vertices[meta.indices[first]],
        vertices[meta.indices[first + 1]], vertices[meta.indices[first + 2]]});
}

} // namespace bvh
