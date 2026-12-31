#include <cuda_runtime.h>
// FCPW sparse-write shaders leave misses untouched. Reset their interaction records
// before querying a permuted batch, including this cost in each timing sample.
__global__ void init_hits(unsigned *p, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        for (int j = 0; j < 8; j++)
            p[10 * i + j] = 0;
        p[10 * i + 8] = 0x7f7fffff;
        p[10 * i + 9] = 0xffffffff;
    }
}
void initializeInteractions(unsigned *p, int n, cudaStream_t stream) {
    init_hits<<<(n + 255) / 256, 256, 0, stream>>>(p, n);
}
