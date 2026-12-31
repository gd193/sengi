#pragma once

#include <array>

namespace bvh {

enum class SahMeasure { SurfaceArea, Perimeter };

struct SahSurface {
    using Vec = std::array<float, 3>;
    SahMeasure measure;

    static float perimeter(const Vec &lo, const Vec &hi) {
        return 2.0f * ((hi[0] - lo[0]) + (hi[1] - lo[1]) + (hi[2] - lo[2]));
    }

    static float area(const Vec &lo, const Vec &hi) {
        const float x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
        return 2.0f * (x * y + y * z + z * x);
    }

    // Only the parent chooses the measure. A flat child of a positive-area
    // parent must still use area, even when the child's area is zero.
    float parent(const Vec &lo, const Vec &hi) {
        if (measure == SahMeasure::SurfaceArea) {
            const float total = area(lo, hi);
            if (total > 0)
                return total;
            measure = SahMeasure::Perimeter;
        }
        return perimeter(lo, hi);
    }

    float child(const Vec &lo, const Vec &hi) const {
        return measure == SahMeasure::SurfaceArea ? area(lo, hi) : perimeter(lo, hi);
    }
};

} // namespace bvh
