// Shared-memory tiled SGEMM: static 2D __shared__ tiles, __syncthreads,
// a #define used in device code, cudaEvent timing.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>

#define TILE 16

__global__ void matmulTiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        int ak = t * TILE + threadIdx.x, bk = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; k++) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

int main() {
    const int M = 1000, N = 777, K = 513;  // none are multiples of TILE
    std::vector<float> A(M * K), B(K * N), C(M * N);
    for (int i = 0; i < M * K; i++) A[i] = ((i * 37) % 101) / 101.0f - 0.5f;
    for (int i = 0; i < K * N; i++) B[i] = ((i * 53) % 89) / 89.0f - 0.5f;

    float *dA, *dB, *dC;
    cudaMalloc(&dA, A.size() * sizeof(float));
    cudaMalloc(&dB, B.size() * sizeof(float));
    cudaMalloc(&dC, C.size() * sizeof(float));
    cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmulTiled<<<grid, block>>>(dA, dB, dC, M, N, K);  // warm-up (compiles the pipeline)

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    const int iters = 10;
    cudaEventRecord(start);
    for (int it = 0; it < iters; it++) matmulTiled<<<grid, block>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    cudaMemcpy(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            double want = 0;
            for (int k = 0; k < K; k++) want += (double)A[r * K + k] * B[k * N + c];
            if (fabs(C[r * N + c] - want) > 1e-3) { printf("FAIL at (%d,%d): %f vs %f\n", r, c, C[r * N + c], want); return 1; }
        }
    printf("tiled_matmul PASS (%dx%dx%d, %.2f ms/iter, %.1f GFLOP/s)\n", M, N, K, ms / iters,
           2.0 * M * N * K * iters / (ms * 1e6));
    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
