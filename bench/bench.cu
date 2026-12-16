// sillyCUDA micro-benchmarks: launch overhead, allocation, copies, memory
// bandwidth, SGEMM and reduction. Each result is spot-checked so a fast but
// wrong kernel can't produce a number. Compare with bench/mlx_baseline.py.
//   tools/sillynvcc -O2 bench/bench.cu -lcublas -o sillybench && ./sillybench
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using clk = std::chrono::steady_clock;
static double us(clk::time_point a) { return std::chrono::duration<double, std::micro>(clk::now() - a).count(); }
#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static void verify(bool ok, const char* what) { if (!ok) { printf("FAIL: %s gave a wrong result\n", what); exit(1); } }

// Median GPU time in ms of `reps` runs of f, timed with events (warm-up excluded).
template <class F> static float gpuMs(F f, int reps = 7) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    f(); CHECK(cudaDeviceSynchronize());
    std::vector<float> t;
    for (int i = 0; i < reps; i++) {
        cudaEventRecord(a); f(); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

__global__ void empty(int* p) { if (threadIdx.x == 9999) p[0] = 1; }
__global__ void copy4(const float4* in, float4* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) out[i] = in[i];
}
__global__ void sgemmNaive(const float* A, const float* B, float* C, int n) {
    int r = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0;
    for (int k = 0; k < n; k++) acc += A[r * n + k] * B[k * n + c];
    C[r * n + c] = acc;
}
#define T 16
__global__ void sgemmTiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[T][T], Bs[T][T];
    int r = blockIdx.y * T + threadIdx.y, c = blockIdx.x * T + threadIdx.x;
    float acc = 0;
    for (int t = 0; t < n; t += T) {
        As[threadIdx.y][threadIdx.x] = A[r * n + t + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * n + c];
        __syncthreads();
        for (int k = 0; k < T; k++) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    C[r * n + c] = acc;
}
__global__ void reduceSum(const float* in, float* out, int n) {
    __shared__ float warpSums[32];
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) v += in[i];
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);
    if (threadIdx.x % 32 == 0) warpSums[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < blockDim.x / 32 ? warpSums[threadIdx.x] : 0;
        for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);
        if (threadIdx.x == 0) atomicAdd(out, v);
    }
}

// C[r][c] of A*B on the CPU, for spot checks.
static double ref(const std::vector<float>& A, const std::vector<float>& B, int n, int r, int c) {
    double s = 0; for (int k = 0; k < n; k++) s += (double)A[r * n + k] * B[k * n + c]; return s;
}

int main() {
    int* d; CHECK(cudaMalloc(&d, 4));
    printf("%-36s %10s\n", "benchmark", "result");

    auto t = clk::now(); empty<<<1, 32>>>(d); CHECK(cudaDeviceSynchronize());
    printf("%-36s %8.2f ms\n", "first launch (pipeline build)", us(t) / 1e3);
    t = clk::now(); for (int i = 0; i < 2000; i++) { empty<<<1, 32>>>(d); cudaDeviceSynchronize(); }
    printf("%-36s %8.1f us\n", "launch + sync round trip", us(t) / 2000);
    t = clk::now(); for (int i = 0; i < 10000; i++) empty<<<1, 32>>>(d); CHECK(cudaDeviceSynchronize());
    printf("%-36s %8.2f us\n", "queued async launch (10k)", us(t) / 10000);
    for (size_t sz : {size_t(4096), size_t(1) << 20, size_t(64) << 20}) {
        void* p; t = clk::now();
        for (int i = 0; i < 200; i++) { cudaMalloc(&p, sz); cudaFree(p); }
        char name[64]; snprintf(name, sizeof name, "cudaMalloc+cudaFree %zu KB", sz >> 10);
        printf("%-36s %8.1f us\n", name, us(t) / 200);
    }

    const int n = 1 << 26;  // 256 MB of floats
    std::vector<float> h(n);
    for (int i = 0; i < n; i++) h[i] = (i % 1000) * 1e-3f;
    float *x, *y; CHECK(cudaMalloc(&x, n * 4)); CHECK(cudaMalloc(&y, n * 4));
    float* pinned; CHECK(cudaMallocHost(&pinned, n * 4));
    double gb = n * 4.0 / 1e9;
    printf("%-36s %8.1f GB/s\n", "cudaMemcpy H2D 256 MB (pageable)", gb / (gpuMs([&] { cudaMemcpy(x, h.data(), n * 4, cudaMemcpyHostToDevice); }, 5) / 1e3));
    printf("%-36s %8.1f GB/s\n", "cudaMemcpy D2H 256 MB (pinned)", gb / (gpuMs([&] { cudaMemcpy(pinned, x, n * 4, cudaMemcpyDeviceToHost); }, 5) / 1e3));
    verify(pinned[12345] == h[12345], "memcpy");
    printf("%-36s %8.1f GB/s\n", "cudaMemcpy D2D 256 MB", 2 * gb / (gpuMs([&] { cudaMemcpy(y, x, n * 4, cudaMemcpyDeviceToDevice); }, 5) / 1e3));

    CHECK(cudaMemset(y, 0, n * 4));
    float ms = gpuMs([&] { copy4<<<4096, 256>>>((const float4*)x, (float4*)y, n / 4); });
    CHECK(cudaMemcpy(pinned, y, n * 4, cudaMemcpyDeviceToHost));
    verify(pinned[n - 1] == h[n - 1] && pinned[777] == h[777], "copy kernel");
    printf("%-36s %8.1f GB/s\n", "copy kernel, float4 (read+write)", 2 * gb / (ms / 1e3));

    float* sum; CHECK(cudaMallocManaged(&sum, 4));
    ms = gpuMs([&] { cudaMemsetAsync(sum, 0, 4); reduceSum<<<1024, 256>>>(x, sum, n); });
    double want = 0; for (int i = 0; i < n; i++) want += h[i];
    verify(fabs(*sum - want) / want < 1e-3, "reduction");
    printf("%-36s %8.1f GB/s\n", "reduction sum, 64M floats", gb / (ms / 1e3));

    const int N = 2048; double flop = 2.0 * N * N * N;
    std::vector<float> A(N * N), B(N * N), C(N * N);
    srand(1); for (auto* v : {&A, &B}) for (auto& e : *v) e = rand() / (float)RAND_MAX - 0.5f;
    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, N * N * 4)); CHECK(cudaMalloc(&dB, N * N * 4)); CHECK(cudaMalloc(&dC, N * N * 4));
    CHECK(cudaMemcpy(dA, A.data(), N * N * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B.data(), N * N * 4, cudaMemcpyHostToDevice));
    auto checkC = [&](const char* what, bool colMajor) {
        CHECK(cudaMemcpy(C.data(), dC, N * N * 4, cudaMemcpyDeviceToHost));
        for (int s = 0; s < 16; s++) {
            int r = (s * 131) % N, c = (s * 977) % N;
            float got = colMajor ? C[c * N + r] : C[r * N + c];
            verify(fabs(got - ref(A, B, N, r, c)) < 1e-2, what);
        }
    };
    dim3 blk(T, T), grd(N / T, N / T);
    ms = gpuMs([&] { sgemmNaive<<<grd, blk>>>(dA, dB, dC, N); }, 3); checkC("naive sgemm", false);
    printf("%-36s %8.1f GFLOP/s\n", "SGEMM 2048 naive kernel", flop / (ms / 1e3) / 1e9);
    ms = gpuMs([&] { sgemmTiled<<<grd, blk>>>(dA, dB, dC, N); }, 3); checkC("tiled sgemm", false);
    printf("%-36s %8.1f GFLOP/s\n", "SGEMM 2048 shared-mem tiled kernel", flop / (ms / 1e3) / 1e9);

    cublasHandle_t hd; cublasCreate(&hd);
    const float one = 1, zero = 0;  // column-major: C^T = B^T A^T, so pass (A, B) as row-major product A*B
    ms = gpuMs([&] { cublasSgemm(hd, CUBLAS_OP_T, CUBLAS_OP_T, N, N, N, &one, dA, N, dB, N, &zero, dC, N); }, 3);
    checkC("cublasSgemm", true);
    printf("%-36s %8.1f GFLOP/s\n", "cublasSgemm 2048 (Accelerate, CPU)", flop / (ms / 1e3) / 1e9);
    printf("all results verified\n");
}
