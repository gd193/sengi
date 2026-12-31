#pragma once

#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

namespace bvh {

// Both validators return nullptr on success, an empty diagnostic on allocation
// failure and a nonempty diagnostic for invalid input.
inline constexpr char validation_out_of_memory[] = "";

// Check all ranges before following any child pointer. A malformed input can be
// arbitrarily deep, so validation uses an explicit stack even for binary trees.
extern "C" const char *validate_tree(int nodes, int refs, const int *left, const int *right,
                                     const int *offset, const int *count, int *postorder) noexcept
    try {
    std::vector<std::uint8_t> covered(refs);
    int total = 0;
    for (int i = 0; i < nodes; ++i) {
        if (count[i] < 0)
            return "tree leaf counts must be nonnegative";
        if (count[i] > 0) {
            if (offset[i] < 0 || offset[i] > refs - count[i])
                return "tree leaf range is outside packed primitive references";
            if (left[i] >= 0 || right[i] >= 0)
                return "tree leaf nodes cannot have child indices";
            for (int j = offset[i]; j < offset[i] + count[i]; ++j) {
                if (covered[j])
                    return "tree leaf primitive ranges overlap";
                covered[j] = 1;
            }
            total += count[i];
        } else {
            if (offset[i] < 0)
                return "tree leaf offsets must be nonnegative";
            if (left[i] < 0 || right[i] < 0)
                return "internal tree nodes must have two children";
            if (left[i] == right[i])
                return "internal tree children must be distinct";
            if (left[i] >= nodes || right[i] >= nodes)
                return "tree child index is outside node arrays";
        }
    }
    if (total != refs)
        return "tree leaf ranges do not cover packed primitive references";

    std::vector<std::uint8_t> seen(nodes);
    std::vector<int> stack{0};
    int next = nodes;
    // Reverse root-right-left order gives left-right-root postorder.
    while (!stack.empty()) {
        const int node = stack.back();
        stack.pop_back();
        if (seen[node])
            return "tree topology contains a cycle or shared child";
        seen[node] = 1;
        postorder[--next] = node;
        if (count[node] == 0) {
            stack.push_back(left[node]);
            stack.push_back(right[node]);
        }
    }
    return next == 0 ? nullptr : "tree contains nodes unreachable from root 0";
} catch (const std::bad_alloc &) {
    return validation_out_of_memory;
} catch (...) {
    return "tree topology validation failed";
}

inline bool valid_boxes(int count, const float *lo, const float *hi) noexcept {
    for (std::size_t i = 0; i < 3 * std::size_t(count); ++i)
        if (!std::isfinite(lo[i]) || !std::isfinite(hi[i]) || lo[i] > hi[i])
            return false;
    return true;
}

// Topology and slot ranges have already been checked. Walk each slot once,
// without sorting leaf offsets or gathering a second copy of the input boxes.
extern "C" const char *validate_bounds(int nodes, int refs, const int *left, const int *right,
                                       const int *offset, const int *count, const int *ids,
                                       const float *lower, const float *upper, const float *lo,
                                       const float *hi) noexcept try {
    std::vector<std::uint8_t> seen(refs);
    for (int i = 0; i < refs; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= refs || seen[id])
            return "tree primitive IDs must be a permutation of the input IDs";
        seen[id] = 1;
    }
    if (!valid_boxes(nodes, lower, upper))
        return "tree bounds must be finite, ordered float32 arrays of shape (nodes, 3)";
    if (!valid_boxes(refs, lo, hi))
        return "primitive bounds must be finite and ordered";

    for (int i = 0; i < nodes; ++i) {
        const auto encloses = [&](const float *min, const float *max, std::size_t id) {
            for (std::size_t a = 0; a < 3; ++a) {
                if (lower[3 * std::size_t(i) + a] > min[3 * id + a] ||
                    upper[3 * std::size_t(i) + a] < max[3 * id + a])
                    return false;
            }
            return true;
        };
        if (count[i]) {
            for (int j = offset[i]; j < offset[i] + count[i]; ++j)
                if (!encloses(lo, hi, ids[j]))
                    return "tree leaf bounds must enclose their primitives";
        } else if (!encloses(lower, upper, left[i]) || !encloses(lower, upper, right[i])) {
            return "tree internal bounds must enclose their children";
        }
    }
    return nullptr;
} catch (const std::bad_alloc &) {
    return validation_out_of_memory;
} catch (...) {
    return "tree bounds validation failed";
}

} // namespace bvh
