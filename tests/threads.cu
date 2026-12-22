// Many host threads using the runtime at once, each on its own stream, plus
// some on the default stream.
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

__global__ void addK(int* x, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += k;
}

int main() {
    const int threads = 8, n = 10000, launches = 300;
    std::atomic<int> failures{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) {
        pool.emplace_back([&, t] {
            cudaStream_t s = 0;
            if (t % 2) cudaStreamCreate(&s);  // odd threads: own stream; even: default stream
            int* d;
            cudaMalloc(&d, n * sizeof(int));
            cudaMemsetAsync(d, 0, n * sizeof(int), s);
            for (int k = 0; k < launches; k++) addK<<<(n + 255) / 256, 256, 0, s>>>(d, t + 1, n);
            std::vector<int> h(n);
            cudaMemcpyAsync(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            for (int i = 0; i < n; i++)
                if (h[i] != launches * (t + 1)) { failures++; printf("FAIL thread %d at %d: %d\n", t, i, h[i]); break; }
            cudaFree(d);
            if (s) cudaStreamDestroy(s);
        });
    }
    for (auto& th : pool) th.join();
    if (failures || cudaGetLastError() != cudaSuccess) return 1;
    printf("threads PASS (%d threads x %d launches)\n", threads, launches);
    return 0;
}
