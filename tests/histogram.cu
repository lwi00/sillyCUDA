// Byte histogram: per-block __shared__ counts with shared-memory atomics,
// merged into global memory with atomicAdd; atomicMax/atomicMin on ints.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#define BINS 256

__global__ void histogram(const unsigned char* data, unsigned int* hist, int* maxVal, int* minVal, int n) {
    __shared__ unsigned int local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        atomicAdd(&local[data[i]], 1);
        atomicMax(maxVal, (int)data[i]);
        atomicMin(minVal, (int)data[i]);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}

int main() {
    const int n = 5000011;
    std::vector<unsigned char> h(n);
    std::vector<unsigned> want(BINS, 0);
    unsigned x = 12345;
    for (int i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        h[i] = 3 + (x >> 24) % 250;  // values in [3, 252]
        want[h[i]]++;
    }

    unsigned char* dData;
    unsigned int* dHist;
    int *dMax, *dMin;
    cudaMalloc(&dData, n);
    cudaMalloc(&dHist, BINS * sizeof(unsigned));
    cudaMallocManaged(&dMax, sizeof(int));
    cudaMallocManaged(&dMin, sizeof(int));
    cudaMemcpy(dData, h.data(), n, cudaMemcpyHostToDevice);
    cudaMemset(dHist, 0, BINS * sizeof(unsigned));
    *dMax = -1;  // managed memory: host writes directly
    *dMin = 1 << 30;

    histogram<<<64, 256>>>(dData, dHist, dMax, dMin, n);
    std::vector<unsigned> got(BINS);
    cudaMemcpy(got.data(), dHist, BINS * sizeof(unsigned), cudaMemcpyDeviceToHost);
    for (int b = 0; b < BINS; b++)
        if (got[b] != want[b]) { printf("FAIL bin %d: %u vs %u\n", b, got[b], want[b]); return 1; }
    if (*dMax != 252 || *dMin != 3) { printf("FAIL max/min: %d %d\n", *dMax, *dMin); return 1; }
    printf("histogram PASS (%d bytes, max=%d min=%d)\n", n, *dMax, *dMin);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
