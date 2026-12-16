// Row softmax, one block per row: __device__ block-reduce helpers that read
// threadIdx and take a pointer into shared memory, a __host__ __device__
// helper used on both sides, pointer locals, expf, -INFINITY.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>

__host__ __device__ inline float invTemperature(int row) { return 1.0f / (1.0f + row % 4); }

__device__ __forceinline__ float blockReduceMax(float v, float* smem) {
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    float r = smem[0];
    __syncthreads();
    return r;
}

__device__ float blockReduceSum(float v, float* smem) {
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float r = smem[0];
    __syncthreads();
    return r;
}

__global__ void softmax(const float* in, float* out, int rows, int cols) {
    __shared__ float smem[256];
    const float* x = in + blockIdx.x * cols;
    float* y = out + blockIdx.x * cols;
    float t = invTemperature(blockIdx.x);
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, x[c] * t);
    m = blockReduceMax(m, smem);
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = expf(x[c] * t - m);
        y[c] = e;
        s += e;
    }
    s = blockReduceSum(s, smem);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) y[c] /= s;
}

int main() {
    const int rows = 97, cols = 1000;
    std::vector<float> h(rows * cols), got(rows * cols);
    for (int i = 0; i < rows * cols; i++) h[i] = sinf(i * 0.37f) * 100.0f;  // expf(100) overflows float: needs the max trick

    float *dIn, *dOut;
    cudaMalloc(&dIn, h.size() * sizeof(float));
    cudaMalloc(&dOut, h.size() * sizeof(float));
    cudaMemcpy(dIn, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    softmax<<<rows, 256>>>(dIn, dOut, rows, cols);
    cudaMemcpy(got.data(), dOut, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int r = 0; r < rows; r++) {
        double m = -1e30, s = 0, t = invTemperature(r);
        for (int c = 0; c < cols; c++) m = fmax(m, h[r * cols + c] * t);
        for (int c = 0; c < cols; c++) s += exp(h[r * cols + c] * t - m);
        for (int c = 0; c < cols; c++) {
            double want = exp(h[r * cols + c] * t - m) / s;
            if (fabs(got[r * cols + c] - want) > 1e-5) { printf("FAIL at (%d,%d): %g vs %g\n", r, c, got[r * cols + c], want); return 1; }
        }
    }
    printf("softmax PASS (%dx%d)\n", rows, cols);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
