// SAXPY: scalar args (int literal passed to a float param), grid-stride loop,
// math builtin, and a pointer offset into an allocation.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>

__global__ void saxpy(int n, float a, const float* __restrict__ x, float* y) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = a * x[i] + sqrtf(y[i]);
}

int main() {
    const int n = 100003, off = 3;  // not a multiple of the block size
    std::vector<float> x(n + off), y(n + off);
    for (int i = 0; i < n + off; i++) { x[i] = i * 0.5f; y[i] = 4.0f; }

    float *dx, *dy;
    cudaMalloc(&dx, (n + off) * sizeof(float));
    cudaMalloc(&dy, (n + off) * sizeof(float));
    cudaMemcpy(dx, x.data(), (n + off) * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y.data(), (n + off) * sizeof(float), cudaMemcpyHostToDevice);

    saxpy<<<64, 128>>>(n, 2, dx + off, dy + off);  // 2 converts to float like real CUDA
    cudaDeviceSynchronize();
    cudaMemcpy(y.data(), dy, (n + off) * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < off; i++)
        if (y[i] != 4.0f) { printf("FAIL: wrote before offset at %d\n", i); return 1; }
    for (int i = 0; i < n; i++) {
        float want = 2.0f * x[i + off] + 2.0f;
        if (fabsf(y[i + off] - want) > 1e-3f * fmaxf(1.0f, want)) { printf("FAIL at %d: %f vs %f\n", i, y[i + off], want); return 1; }
    }
    cudaFree(dx); cudaFree(dy);
    printf("saxpy PASS (%d elements)\n", n);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
