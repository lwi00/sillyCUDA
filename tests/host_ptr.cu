// Plain host memory on a unified-memory GPU: malloc'd, std::vector, stack and
// interior pointers passed straight to kernels; big copies taking the GPU blit
// path while the GPU is busy.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void scale(float* x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= a;
}

__global__ void addOne(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += 1.0f;
}

__global__ void spin(float* x, int iters) {
    float v = x[threadIdx.x];
    for (int k = 0; k < iters; k++) v = v * 0.999f + 0.001f;
    x[threadIdx.x] = v;
}

int main() {
    // malloc'd, with an interior (unaligned) pointer
    const int n = 100000;
    float* m = (float*)malloc((n + 3) * sizeof(float));
    for (int i = 0; i < n + 3; i++) m[i] = i;
    scale<<<(n + 255) / 256, 256>>>(m + 3, 2.0f, n);
    cudaDeviceSynchronize();
    for (int i = 0; i < 3; i++) if (m[i] != i) { printf("FAIL: wrote before pointer\n"); return 1; }
    for (int i = 3; i < n + 3; i++) if (m[i] != 2.0f * i) { printf("FAIL malloc at %d: %f\n", i, m[i]); return 1; }
    free(m);

    // std::vector and a stack array
    std::vector<float> v(5000, 1.5f);
    scale<<<20, 256>>>(v.data(), 4.0f, 5000);
    float stack[64];
    for (int i = 0; i < 64; i++) stack[i] = i;
    scale<<<1, 64>>>(stack, -1.0f, 64);
    cudaDeviceSynchronize();
    for (float x : v) if (x != 6.0f) { printf("FAIL vector: %f\n", x); return 1; }
    for (int i = 0; i < 64; i++) if (stack[i] != -i) { printf("FAIL stack at %d\n", i); return 1; }

    // Many dependent launches on one host buffer: every launch must see the last one's writes.
    std::vector<float> acc(1 << 16, 0.0f);
    for (int k = 0; k < 1000; k++) scale<<<256, 256>>>(acc.data(), 1.0f, 1 << 16), addOne<<<256, 256>>>(acc.data(), 1 << 16);
    cudaDeviceSynchronize();
    for (float x : acc) if (x != 1000.0f) { printf("FAIL dependent host launches: %f\n", x); return 1; }

    // Free and reallocate same-size buffers (often the same address, new pages):
    // a stale wrapper would write into the old memory.
    for (int r = 0; r < 20; r++) {
        float* f = (float*)malloc(1 << 20);
        for (int i = 0; i < (1 << 18); i++) f[i] = r;
        addOne<<<1024, 256>>>(f, 1 << 18);
        cudaDeviceSynchronize();
        for (int i = 0; i < (1 << 18); i++) if (f[i] != r + 1) { printf("FAIL realloc round %d at %d: %f\n", r, i, f[i]); return 1; }
        free(f);
    }

    // 64 MB copies while the GPU is busy: goes through the blit path, ordered after the kernel.
    const size_t big = 16 << 20;
    std::vector<float> src(big), back(big);
    for (size_t i = 0; i < big; i++) src[i] = (float)(i % 1000);
    float *d, *busy;
    cudaMalloc(&d, big * sizeof(float));
    cudaMalloc(&busy, 256 * sizeof(float));
    spin<<<1, 256>>>(busy, 1000000);
    cudaMemcpy(d, src.data(), big * sizeof(float), cudaMemcpyHostToDevice);
    scale<<<(unsigned)(big / 256), 256>>>(d, 0.5f, (int)big);
    cudaMemcpy(back.data(), d, big * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < big; i++) if (back[i] != src[i] * 0.5f) { printf("FAIL big copy at %zu\n", i); return 1; }

    if (cudaGetLastError() != cudaSuccess) { printf("FAIL: error\n"); return 1; }
    printf("host_ptr PASS (malloc, vector, stack, 1000 dependent launches, realloc, 64 MB blit copies)\n");
    return 0;
}
