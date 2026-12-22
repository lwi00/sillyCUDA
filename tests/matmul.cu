// Naive matrix multiply with a 2D grid (dim3, .x and .y indices).
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>

__global__ void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

int main() {
    const int M = 129, N = 67, K = 45;  // odd sizes exercise the bounds check
    std::vector<float> A(M * K), B(K * N), C(M * N);
    for (int i = 0; i < M * K; i++) A[i] = (i % 7) - 3;
    for (int i = 0; i < K * N; i++) B[i] = (i % 5) * 0.25f;

    float *dA, *dB, *dC;
    cudaMalloc(&dA, A.size() * sizeof(float));
    cudaMalloc(&dB, B.size() * sizeof(float));
    cudaMalloc(&dC, C.size() * sizeof(float));
    cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul<<<grid, block>>>(dA, dB, dC, M, N, K);
    cudaMemcpy(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            float want = 0;
            for (int k = 0; k < K; k++) want += A[r * K + k] * B[k * N + c];
            if (fabsf(C[r * N + c] - want) > 1e-3f) { printf("FAIL at (%d,%d): %f vs %f\n", r, c, C[r * N + c], want); return 1; }
        }
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    printf("matmul PASS (%dx%d * %dx%d)\n", M, K, K, N);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
