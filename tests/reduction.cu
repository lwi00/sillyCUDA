// Block reduction: grid-stride loop, warp shuffles in a __device__ helper,
// dynamic (extern) shared memory, float and int atomics into global memory.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

__device__ float warpReduceSum(float v) {
    for (int off = warpSize / 2; off > 0; off /= 2) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__global__ void reduceSum(const float* in, float* out, int* positives, int n) {
    extern __shared__ float warpSums[];
    float v = 0.0f;
    int pos = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        v += in[i];
        pos += in[i] > 0.0f;
    }
    atomicAdd(positives, pos);
    v = warpReduceSum(v);
    int lane = threadIdx.x % warpSize, warp = threadIdx.x / warpSize;
    if (lane == 0) warpSums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < blockDim.x / warpSize ? warpSums[lane] : 0.0f;
        v = warpReduceSum(v);
        if (lane == 0) atomicAdd(out, v);
    }
}

int main() {
    const int n = (1 << 22) + 17;
    std::vector<float> h(n);
    srand(42);
    double want = 0, absSum = 0;
    int wantPos = 0;
    for (int i = 0; i < n; i++) {
        h[i] = (rand() % 2001 - 1000) / 1000.0f;
        want += h[i]; absSum += fabs(h[i]); wantPos += h[i] > 0;
    }

    float *dIn, *dOut;
    int* dPos;
    cudaMalloc(&dIn, n * sizeof(float));
    cudaMalloc(&dOut, sizeof(float));
    cudaMalloc(&dPos, sizeof(int));
    cudaMemcpy(dIn, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dOut, 0, sizeof(float));
    cudaMemset(dPos, 0, sizeof(int));

    const int threads = 256, blocks = 120;
    reduceSum<<<blocks, threads, (threads / 32) * sizeof(float)>>>(dIn, dOut, dPos, n);
    if (cudaGetLastError() != cudaSuccess) { printf("FAIL: launch\n"); return 1; }

    float got;
    int gotPos;
    cudaMemcpy(&got, dOut, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&gotPos, dPos, sizeof(int), cudaMemcpyDeviceToHost);
    if (fabs(got - want) > 1e-5 * absSum) { printf("FAIL sum: %f vs %f\n", got, want); return 1; }
    if (gotPos != wantPos) { printf("FAIL positives: %d vs %d\n", gotPos, wantPos); return 1; }
    printf("reduction PASS (sum=%.3f, %d positives of %d)\n", got, gotPos, n);
    return 0;
}
