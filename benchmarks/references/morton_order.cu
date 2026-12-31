#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "morton_order.h"
#include "cuda_fixture.h"
#include <stdexcept>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include "builtin.h"
#include "sengi/util/native/morton.h"

struct Box {
    wp::vec3 lo, hi;
};
struct Join {
    __device__ Box operator()(Box a, Box b) const {
        for (int j = 0; j < 3; j++) {
            a.lo[j] = fminf(a.lo[j], b.lo[j]);
            a.hi[j] = fmaxf(a.hi[j], b.hi[j]);
        }
        return a;
    }
};
__device__ wp::vec3 pos(const float *a, const float *b, int stride, int i) {
    wp::vec3 p;
    for (int j = 0; j < 3; j++)
        p[j] = b ? 0.5f * (a[i * stride + j] + b[i * stride + j]) : a[i * stride + j];
    return p;
}
__global__ void bounds(const float *a, const float *b, int stride, int n, Box *boxes) {
    Box v = {wp::vec3(INFINITY), wp::vec3(-INFINITY)};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        auto p = pos(a, b, stride, i);
        v = Join{}(v, {p, p});
    }
    using R = cub::BlockReduce<Box, 256>;
    __shared__ typename R::TempStorage tmp;
    v = R(tmp).Reduce(v, Join{});
    if (!threadIdx.x)
        boxes[blockIdx.x] = v;
}
__global__ void makeScale(Box *boxes, int n, Box *norm) {
    using R = cub::BlockReduce<Box, 256>;
    __shared__ typename R::TempStorage tmp;
    Box v = boxes[threadIdx.x % n];
    for (int i = threadIdx.x + 256; i < n; i += 256)
        v = Join{}(v, boxes[i]);
    v = R(tmp).Reduce(v, Join{});
    if (!threadIdx.x)
        *norm = {v.lo, bvh::morton_scale(v.lo, v.hi, 63)};
}
__global__ void encode(const float *a, const float *b, int stride, int n, Box *norm, uint64_t *k,
                       int *ix) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        k[i] = bvh::morton_code(pos(a, b, stride, i), norm->lo, norm->hi);
        ix[i] = i;
    }
}
template <bool scatter>
__global__ void reorder(const unsigned *a, unsigned *b, int width, int n, const int *ix) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = ix[i];
        int src = scatter ? i : j, dst = scatter ? j : i;
        for (int k = 0; k < width; k++)
            b[dst * width + k] = a[src * width + k];
    }
}
struct Field {
    unsigned *bound, *workspace;
    int width;
};
struct MortonBatch::Storage {
    int count, blocks;
    Box *boxes, *normalization;
    uint64_t *keys, *sortedKeys;
    int *sequence, *permutation;
    size_t scratchBytes = 0;
    void *scratch = nullptr;
    std::vector<Field> inputs, outputs;
};
template <class T> static void allocate(T *&pointer, size_t count) {
    check(cudaMalloc(&pointer, count * sizeof(T)));
}

MortonBatch::MortonBatch(int count, bool centers) : storage(new Storage{}), useBoxCenters(centers) {
    auto &s = *storage;
    s.count = count;
    s.blocks = std::min((count + 255) / 256, 512);
    allocate(s.boxes, s.blocks);
    allocate(s.normalization, 1);
    allocate(s.keys, count);
    allocate(s.sortedKeys, count);
    allocate(s.sequence, count);
    allocate(s.permutation, count);
    check(cub::DeviceRadixSort::SortPairs(nullptr, s.scratchBytes, s.keys, s.sortedKeys, s.sequence,
                                       s.permutation, count, 0, 63));
    check(cudaMalloc(&s.scratch, s.scratchBytes));
}

void MortonBatch::addField(void *pointer, int bytes, bool output) {
    auto &s = *storage;
    if (bytes <= 0 || bytes % sizeof(unsigned))
        throw std::invalid_argument("expected whole words per query row");
    Field field{static_cast<unsigned *>(pointer), nullptr, bytes / int(sizeof(unsigned))};
    allocate(field.workspace, size_t(s.count) * field.width);
    (output ? s.outputs : s.inputs).push_back(field);
}

std::vector<double> MortonBatch::measure(cudaStream_t stream, int warmups, int launches,
                                         int repeats, const std::function<void()> &query) {
    auto &s = *storage;
    for (auto f : s.inputs)
        check(cudaMemcpyAsync(f.workspace, f.bound, size_t(s.count) * f.width * sizeof(unsigned),
                              cudaMemcpyDeviceToDevice, stream));
    auto first = s.inputs.at(0);
    auto lower = reinterpret_cast<const float *>(first.workspace);
    auto upper =
        useBoxCenters ? reinterpret_cast<const float *>(s.inputs.at(1).workspace) : nullptr;
    const int blocks = (s.count + 255) / 256;
    auto pipeline = [&] {
        bounds<<<s.blocks, 256, 0, stream>>>(lower, upper, first.width, s.count, s.boxes);
        makeScale<<<1, 256, 0, stream>>>(s.boxes, s.blocks, s.normalization);
        encode<<<blocks, 256, 0, stream>>>(lower, upper, first.width, s.count, s.normalization,
                                           s.keys, s.sequence);
        check(cub::DeviceRadixSort::SortPairs(s.scratch, s.scratchBytes, s.keys, s.sortedKeys,
                                           s.sequence, s.permutation, s.count, 0, 63, stream));
        for (auto f : s.inputs)
            reorder<false>
                <<<blocks, 256, 0, stream>>>(f.workspace, f.bound, f.width, s.count, s.permutation);
        query();
        for (auto f : s.outputs)
            reorder<true>
                <<<blocks, 256, 0, stream>>>(f.bound, f.workspace, f.width, s.count, s.permutation);
    };
    auto times = graphSamples(pipeline, stream, std::max(1, warmups), launches, repeats);
    // Native export code reads the bound buffers. Copy the already restored
    // results there once, outside measurement, for validation and serialization.
    for (auto f : s.outputs)
        check(cudaMemcpyAsync(f.bound, f.workspace, size_t(s.count) * f.width * 4,
                           cudaMemcpyDeviceToDevice, stream));
    check(cudaStreamSynchronize(stream));
    return times;
}

MortonBatch::~MortonBatch() {
    auto &s = *storage;
    for (auto f : s.inputs)
        cudaFree(f.workspace);
    for (auto f : s.outputs)
        cudaFree(f.workspace);
    cudaFree(s.boxes);
    cudaFree(s.normalization);
    cudaFree(s.keys);
    cudaFree(s.sortedKeys);
    cudaFree(s.sequence);
    cudaFree(s.permutation);
    cudaFree(s.scratch);
    delete storage;
}
