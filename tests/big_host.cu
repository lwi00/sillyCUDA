// Host buffers over 128 MB: macOS splits them into several VM map entries, so the
// runtime must wrap all of them for blits (memcpy/memset) and kernel arguments.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void fill(float* y, long n, float v) {
    for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)blockDim.x * gridDim.x) y[i] = v;
}

static int check(const std::vector<float>& g, float want, const char* what) {
    for (size_t i = 0; i < g.size(); i++)
        if (g[i] != want) { printf("FAIL %s: %f at %zu of %zu\n", what, g[i], i, g.size()); return 1; }
    return 0;
}

int main() {
    const long n = 192L << 18;  // 192 MB of floats
    std::vector<float> h(n, 7.0f), g(n);
    float* d;
    cudaMalloc(&d, n * 4);
    cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g.data(), d, n * 4, cudaMemcpyDeviceToHost);
    if (check(g, 7.0f, "memcpy round trip")) return 1;
    cudaMemset(g.data(), 0, n * 4);  // host memory through the blit path
    cudaDeviceSynchronize();
    if (check(g, 0.0f, "host memset")) return 1;
    std::vector<float> fresh(n, 1.0f);  // never copied, so no wrapper exists for it yet
    fill<<<1024, 256>>>(fresh.data(), n, 3.0f);  // kernel writing pageable host memory directly
    cudaDeviceSynchronize();
    if (check(fresh, 3.0f, "kernel on host pointer")) return 1;
    if (cudaGetLastError() != cudaSuccess) { printf("FAIL: error\n"); return 1; }
    printf("big_host PASS\n");
    return 0;
}
