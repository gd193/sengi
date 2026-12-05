#pragma once
#include "builtin.h"
#include "../../../util/native/compensated.h"

namespace bvh {

template <typename A>
CUDA_CALLABLE inline bool segment_intersects(const wp::vec3 &a, const wp::vec3 &b,
                                              const wp::vec3 &lo, const wp::vec3 &hi) {
    auto enter = A::from_float(0.0f), leave = A::from_float(1.0f);
    for (unsigned axis = 0; axis < 3; ++axis) {
        const auto origin = A::from_float(a[axis]);
        const auto direction = A::sub(A::from_float(b[axis]), origin);
        if (A::sign(direction) == 0) {
            if (a[axis] < lo[axis] || a[axis] > hi[axis])
                return false;
            continue;
        }
        // Closed candidate interval under the selected subtraction and
        // division bounds. The index's directed box walk remains independent.
        const auto first = A::div(A::sub(A::from_float(lo[axis]), origin), direction);
        const auto last = A::div(A::sub(A::from_float(hi[axis]), origin), direction);
        enter = max_value<A>(enter, min_value<A>(first, last));
        leave = min_value<A>(leave, max_value<A>(first, last));
        if (A::compare(enter, leave) > 0)
            return false;
    }
    return true;
}

} // namespace bvh
