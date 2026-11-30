#pragma once

namespace fixture {

template <typename Nodes, typename Counts>
inline CUDA_CALLABLE bool full_cone_visible(const Nodes &left, const Counts &counts, int node)
{
    // Every feature is eligible. Interior nodes may contain features in descendants.
    return left.data[node] >= 0 || counts.data[node] > 0;
}

}
