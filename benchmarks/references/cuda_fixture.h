#pragma once
#include <cuda_runtime.h>
#include "fixture.h"
#include <cstdint>
#include <type_traits>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <string>

inline void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}

template<class T> T* upload(const std::vector<T>& v) {
    T* p;
    check(cudaMalloc(&p, std::max(size_t(1), v.size()) * sizeof(T)));
    if (v.size())
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template<class T> void save(const std::string& p, T* d, size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    writeArray(p, v);
}

// Upstream sorted lists emit directly. Heap sorts its existing encoded entries in place.
template<int K> __device__ void sift_entries(uint64_t (&entry)[K], int root, int n) {
    while (2 * root + 1 < n) {
        int child = 2 * root + 1;
        if (child + 1 < n && entry[child] < entry[child + 1])
            ++child;
        if (entry[root] >= entry[child])
            break;
        uint64_t a = entry[root];
        entry[root] = entry[child];
        entry[child] = a;
        root = child;
    }
}

template<int K> __device__ void sort_entries(uint64_t (&entry)[K]) {
    // Upstream HeapCandidateList already supplies a max heap.
    for (int end = K - 1; end > 0; --end) {
        uint64_t a = entry[0];
        entry[0] = entry[end];
        entry[end] = a;
        sift_entries(entry, 0, end);
    }
}

template<class Launch>
std::vector<double> eventSamples(Launch launch, cudaStream_t stream, const Fixture &fixture,
                                 bool capture) {
    const int launches = fixture.launches, repeats = fixture.repeats;
    // Warm the resident query workload before timing.
    for (int i = 0; i < fixture.warmups; ++i)
        launch();
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));

    auto batch = [&] {
        for (int i = 0; i < launches; ++i)
            launch();
    };
    cudaGraph_t g{};
    cudaGraphExec_t x{};
    if (capture) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        batch();
        check(cudaStreamEndCapture(stream, &g));
        check(cudaGraphInstantiate(&x, g, nullptr, nullptr, 0));
    }
    auto submit = [&] {
        if (capture)
            check(cudaGraphLaunch(x, stream));
        else
            batch();
    };
    warmGraph(fixture, [&] {
        submit();
        check(cudaStreamSynchronize(stream));
    });

    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    std::vector<double> samples;
    for (int i = 0; i < repeats; ++i) {
        check(cudaEventRecord(a, stream));
        submit();
        check(cudaEventRecord(b, stream));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms, a, b));
        samples.push_back(ms / launches);
    }
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    if (capture) {
        check(cudaGraphExecDestroy(x));
        check(cudaGraphDestroy(g));
    }
    return samples;
}

template<class Launch>
void measure(Launch launch, const Fixture &fixture, cudaStream_t stream,
             const std::string& prefix) {
    writeSamples(prefix, eventSamples(launch, stream, fixture, true));
}

template<class Run>
void dispatchK(const NativeCase &item, Run run) {
    switch (item.integer("k")) {
    case 1: return run(std::integral_constant<int, 1>{});
    case 4: return run(std::integral_constant<int, 4>{});
    case 8: return run(std::integral_constant<int, 8>{});
    case 16: return run(std::integral_constant<int, 16>{});
    case 32: return run(std::integral_constant<int, 32>{});
    case 64: return run(std::integral_constant<int, 64>{});
    case 128: return run(std::integral_constant<int, 128>{});
    default: throw std::runtime_error("unsupported K");
    }
}

template<class Launch>
void runKnn(const Fixture &fixture, const NativeCase &item, cudaStream_t stream, Launch launch) {
    int n = item.count, k = item.integer("k");
    float *scores;
    int *ids, *counts, *status;
    check(cudaMalloc(&scores, n * k * sizeof(float)));
    check(cudaMalloc(&ids, n * k * sizeof(int)));
    check(cudaMalloc(&counts, n * sizeof(int)));
    check(cudaMalloc(&status, n * sizeof(int)));
    measure([&] { launch(scores, ids, counts, status); }, fixture, stream, item.prefix);
    save(item.prefix + ".scores", scores, n * k);
    save(item.prefix + ".ids", ids, n * k);
    save(item.prefix + ".count", counts, n);
    save(item.prefix + ".status", status, n);
    check(cudaFree(scores));
    check(cudaFree(ids));
    check(cudaFree(counts));
    check(cudaFree(status));
}
