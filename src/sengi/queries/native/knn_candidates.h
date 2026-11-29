#pragma once
#include "../../bvh/traversal/native/traversal.h"

namespace bvh {
// The host specialization selects register-list or heap storage.
// Separate standard-layout records keep the native ABI and ID-only storage.
template<int K, bool Small, int PayloadBytes = 0, int PayloadAlign = 1> struct KnnCandidates;

template<int K> struct KnnCandidates<K, true, 0, 1> {
    float scores[K];
    int32_t ids[K];
    int32_t size;
    CUDA_CALLABLE KnnCandidates() : size(0) {
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            scores[i] = INFINITY;
            ids[i] = -1;
        }
    }
};

template<int K> struct KnnCandidates<K, false, 0, 1> {
    uint64_t entries[K];
    int32_t size;
    CUDA_CALLABLE KnnCandidates() : size(0) {}
};

template<int K, int Bytes, int Align> struct KnnCandidates<K, true, Bytes, Align> {
    float scores[K];
    int32_t ids[K];
    int32_t size;
    alignas(Align) unsigned char payloads[K][Bytes];
    CUDA_CALLABLE KnnCandidates() : size(0) {
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            scores[i] = INFINITY;
            ids[i] = -1;
            for (int byte = 0; byte < Bytes; ++byte) payloads[i][byte] = 0;
        }
    }
};

template<int K, int Bytes, int Align> struct KnnCandidates<K, false, Bytes, Align> {
    int32_t payload_indices[K];
    uint64_t entries[K];
    int32_t size;
    alignas(Align) unsigned char payloads[K][Bytes];
    CUDA_CALLABLE KnnCandidates() : size(0) {}
};

template<int K, bool Small, int Bytes, int Align, typename Payload>
CUDA_CALLABLE inline void knn_get_payload(const KnnCandidates<K, Small, Bytes, Align>& c,
                                             int index, Payload& payload) {
    static_assert(sizeof(Payload) == Bytes && alignof(Payload) == Align);
    if constexpr (!Small) index = c.payload_indices[index];
    memcpy(&payload, c.payloads[index], Bytes);
}

struct KnnNoPayload {};

template<int K, bool Small, int Bytes, int Align, typename Payload = KnnNoPayload>
CUDA_CALLABLE inline void knn_insert(KnnCandidates<K, Small, Bytes, Align>& c, float score,
                                      int id, Payload payload = {}) {
    const int n = c.size;
    if constexpr (Small) {
        // Constant indices let CUDA keep these candidate lists in registers.
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            const float previous_score = c.scores[i];
            const int previous_id = c.ids[i];
            const bool replace = previous_score > score;
            if constexpr (Bytes > 0) {
                Payload previous;
                knn_get_payload(c, i, previous);
                if (replace) {
                    memcpy(c.payloads[i], &payload, Bytes);
                    payload = previous;
                }
            }
            c.scores[i] = replace ? score : previous_score;
            c.ids[i] = replace ? id : previous_id;
            score = replace ? previous_score : score;
            id = replace ? previous_id : id;
        }
        if (n < K) c.size = n+1;
    } else {
        int payload_index = n;
        // Keep the ID in the low word for storage. Compare only the score.
        const uint64_t value = cache_entry(uint32_t(id), score);
        if (n < K) {
            int p = n;
            c.size = n+1;
            while (p > 0) {
                const int parent = (p-1)/4;
                if (score <= entry_score(c.entries[parent])) break;
                c.entries[p] = c.entries[parent];
                if constexpr (Bytes > 0) c.payload_indices[p] = c.payload_indices[parent];
                p = parent;
            }
            c.entries[p] = value;
            if constexpr (Bytes > 0) c.payload_indices[p] = payload_index;
        } else {
            if (score >= entry_score(c.entries[0])) return;
            if constexpr (Bytes > 0) payload_index = c.payload_indices[0];
            int p = 0;
            // Four children shorten the sift. Retain the selected value to
            // avoid reloading it through a runtime-selected local index.
            while (4*p+1 < K) {
                int child = 4*p+1;
                uint64_t child_value = c.entries[child];
                #pragma unroll
                for (int offset = 1; offset < 4; ++offset) {
                    const int other = 4*p+1+offset;
                    if (other < K) {
                        const uint64_t other_value = c.entries[other];
                        if (entry_score(other_value) > entry_score(child_value)) {
                            child = other;
                            child_value = other_value;
                        }
                    }
                }
                if (entry_score(child_value) <= entry_score(value)) break;
                c.entries[p] = child_value;
                if constexpr (Bytes > 0) c.payload_indices[p] = c.payload_indices[child];
                p = child;
            }
            c.entries[p] = value;
            if constexpr (Bytes > 0) c.payload_indices[p] = payload_index;
        }
        if constexpr (Bytes > 0) memcpy(c.payloads[payload_index], &payload, Bytes);
    }
}

template<int K, bool Small, int Bytes, int Align>
CUDA_CALLABLE inline float knn_score(const KnnCandidates<K, Small, Bytes, Align>& c, int i) {
    if constexpr (Small) return c.scores[i];
    else return entry_score(c.entries[i]);
}
template<int K, bool Small, int Bytes, int Align>
CUDA_CALLABLE inline int knn_id(const KnnCandidates<K, Small, Bytes, Align>& c, int i) {
    if constexpr (Small) return c.ids[i];
    else return static_cast<int32_t>(uint32_t(c.entries[i]));
}
template<int K, bool Small, int Bytes, int Align>
CUDA_CALLABLE inline float knn_limit(const KnnCandidates<K, Small, Bytes, Align>& c, float initial) {
    return c.size < K ? initial : knn_score(c, Small ? K-1 : 0);
}
template<int K, bool Small, int Bytes, int Align>
CUDA_CALLABLE inline void knn_sort(KnnCandidates<K, Small, Bytes, Align>& c) {
    if constexpr (!Small) {
        for (int end = c.size-1; end > 0; --end) {
            const uint64_t value = c.entries[end];
            int payload_index = -1;
            if constexpr (Bytes > 0) {
                payload_index = c.payload_indices[end];
                c.payload_indices[end] = c.payload_indices[0];
            }
            c.entries[end] = c.entries[0];
            int p = 0;
            while (4*p+1 < end) {
                int child = 4*p+1;
                uint64_t child_value = c.entries[child];
                #pragma unroll
                for (int offset = 1; offset < 4; ++offset) {
                    const int other = 4*p+1+offset;
                    if (other < end) {
                        const uint64_t other_value = c.entries[other];
                        if (entry_score(other_value) > entry_score(child_value)) {
                            child = other;
                            child_value = other_value;
                        }
                    }
                }
                if (entry_score(child_value) <= entry_score(value)) break;
                c.entries[p] = child_value;
                if constexpr (Bytes > 0) c.payload_indices[p] = c.payload_indices[child];
                p = child;
            }
            c.entries[p] = value;
            if constexpr (Bytes > 0) c.payload_indices[p] = payload_index;
        }
    }
}
} // namespace bvh
