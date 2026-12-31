#pragma once

#include "../../geometry/native/sah_measure.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <span>

namespace bvh {

using Vec = std::array<float, 3>;
struct Box {
    Vec lo, hi;
    void include(const Box &other) {
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(other.lo[a], lo[a]);
            hi[a] = std::max(other.hi[a], hi[a]);
        }
    }
};

struct Reference {
    Box box;
    Vec center;
};

struct Bin {
    Box box;
    int count = 0;
    void add(const Box &bounds, int n) {
        if (count)
            box.include(bounds);
        else
            box = bounds;
        count += n;
    }
    void merge(const Bin &other) {
        if (other.count)
            add(other.box, other.count);
    }
};

struct Split {
    int axis = -1;
    float coordinate = 0;
    double cost = INFINITY;
};

// Eight bins per axis, in one pass over the references. The parent chooses
// one measure for the entire sweep, including degenerate child boxes.
inline Split choose_split(std::span<const int> ids, const Reference *refs, const Box &box,
                          SahSurface surface) {
    constexpr int bins = 8;
    const double total = surface.parent(box.lo, box.hi);
    if (total <= 0)
        return {};
    const double inv = 1.0 / total;
    Vec width;
    Bin bucket[3][bins]{};
    for (int a = 0; a < 3; ++a)
        width[a] = (box.hi[a] - box.lo[a]) / bins;
    for (int id : ids) {
        const auto &ref = refs[id];
        for (int a = 0; a < 3; ++a) {
            if (width[a] > 0) {
                const float f = (ref.center[a] - box.lo[a]) / width[a];
                const int b = std::isfinite(f) ? int(std::clamp(f, 0.0f, float(bins - 1))) : 0;
                bucket[a][b].add(ref.box, 1);
            }
        }
    }
    Split best;
    for (int a = 0; a < 3; ++a) {
        if (width[a] <= 0)
            continue;
        Bin right[bins + 1]{};
        for (int b = bins - 1; b > 0; --b) {
            right[b] = right[b + 1];
            right[b].merge(bucket[a][b]);
        }
        Bin left{};
        for (int b = 1; b < bins; ++b) {
            left.merge(bucket[a][b - 1]);
            const auto &r = right[b];
            if (!left.count || !r.count)
                continue;
            // Box measures are FP32. The original host cost uses Python floats.
            const double lsa = surface.child(left.box.lo, left.box.hi);
            const double rsa = surface.child(r.box.lo, r.box.hi);
            const double cost = 1.0 + inv * (lsa * left.count + rsa * r.count);
            if (cost < best.cost)
                best = {a, box.lo[a] + b * width[a], cost};
        }
    }
    return best;
}

struct Node {
    Box box;
    int begin, count;
    // In scratch, the right subtree starts after the left subtree's reserved range.
    int left_refs;
};

struct Builder {
    const Reference *refs;
    int *ids, *scratch;
    int leaf_size;
    SahSurface surface;

    int partition(int begin, int end, Split split) const {
        int mid = begin, n = 0;
        for (int i = begin; i < end; ++i) {
            int id = ids[i];
            if (refs[id].center[split.axis] < split.coordinate)
                ids[mid++] = id;
            else
                scratch[begin + n++] = id;
        }
        std::copy_n(scratch + begin, n, ids + mid);
        // Rounding the winning coordinate can put every centroid on one side.
        return mid == begin || mid == end ? std::midpoint(begin, end) : mid;
    }

    // Subtrees with k references reserve 2k-1 slots. Neither partitioning nor
    // node allocation shares a cursor with another task.
    std::size_t build(Node *node, int begin, int end, int depth_left, int workers) const {
        const int n = end - begin;
        node->box = refs[ids[begin]].box;
        for (int i = begin + 1; i < end; ++i)
            node->box.include(refs[ids[i]].box);
        Split split;
        if (n > leaf_size)
            split = choose_split({ids + begin, std::size_t(n)}, refs, node->box, surface);
        if (split.cost > n) {
            node->begin = begin;
            node->count = n;
            return 1;
        }
        if (!depth_left)
            throw DepthExceeded{};
        const int mid = partition(begin, end, split);
        node->count = 0;
        node->left_refs = mid - begin;
        auto *right = node + 2 * std::size_t(mid - begin);
        // Bound both parallelism and thread startup cost. Give each side a
        // share of the available workers proportional to its reference count.
        constexpr int grain = 8192;
        workers = std::min(workers, std::max(1, n / grain));
        if (workers > 1 && std::min(mid - begin, end - mid) >= grain / 2) {
            const int share =
                std::clamp(int(std::int64_t(workers) * (mid - begin) / n), 1, workers - 1);
            auto left = std::async(std::launch::async | std::launch::deferred, [=, this] {
                return build(node + 1, begin, mid, depth_left - 1, share);
            });
            const auto nr = build(right, mid, end, depth_left - 1, workers - share);
            return 1 + left.get() + nr;
        }
        const auto nl = build(node + 1, begin, mid, depth_left - 1, workers);
        return 1 + nl + build(right, mid, end, depth_left - 1, workers);
    }
    struct DepthExceeded {};
};

// Number sibling pairs before descending left, independently of task completion order.
struct Payload {
    float *lower, *upper;
    int *left, *right, *offset, *count;
    int next = 1;

    void emit(const Node *node, int id) {
        std::copy_n(node->box.lo.data(), 3, lower + 3 * std::size_t(id));
        std::copy_n(node->box.hi.data(), 3, upper + 3 * std::size_t(id));
        count[id] = node->count;
        if (node->count) {
            offset[id] = node->begin;
            left[id] = right[id] = -1;
        } else {
            offset[id] = 0;
            const int first = next;
            next += 2;
            left[id] = first;
            right[id] = first + 1;
            emit(node + 1, first);
            emit(node + 2 * std::size_t(node->left_refs), first + 1);
        }
    }
};

// Return the number of initialized nodes, or a negative status across the C ABI.
extern "C" int sah_build(int n, int leaf_size, int max_depth, int workers, const float *lo,
                         const float *hi, int *ids, float *lower, float *upper, int *left,
                         int *right, int *offset, int *count, int measure) noexcept try {
    Payload output{lower, upper, left, right, offset, count};
    static_assert(sizeof(int) == 4 && sizeof(float) == 4);
    auto refs = std::make_unique_for_overwrite<Reference[]>(n);
    auto scratch = std::make_unique_for_overwrite<int[]>(n);
    auto nodes =
        std::make_unique_for_overwrite<Node[]>(n <= leaf_size ? 1 : 2 * std::size_t(n) - 1);
    std::iota(ids, ids + n, 0);
    for (std::size_t i = 0; i < std::size_t(n); ++i) {
        auto &ref = refs[i];
        for (int a = 0; a < 3; ++a) {
            ref.box.lo[a] = lo[3 * i + a];
            ref.box.hi[a] = hi[3 * i + a];
            ref.center[a] = 0.5f * (ref.box.lo[a] + ref.box.hi[a]);
        }
    }
    Builder builder{refs.get(), ids, scratch.get(), leaf_size, {static_cast<SahMeasure>(measure)}};
    const auto size = builder.build(nodes.get(), 0, n, max_depth, workers);
    if (size > std::numeric_limits<int>::max())
        return -2;
    output.emit(nodes.get(), 0);
    return output.next;
} catch (const Builder::DepthExceeded &) {
    return -1;
} catch (const std::bad_alloc &) {
    return -3;
} catch (...) {
    return -4;
}

} // namespace bvh
