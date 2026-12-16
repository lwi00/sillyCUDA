// Streams and events: batched dependent launches keep their order, async
// copies/memsets, cross-stream cudaStreamWaitEvent, legacy default-stream
// ordering, queries and event timing.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <atomic>
#include <thread>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

__global__ void addOne(int* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += 1;
}

__global__ void addInto(int* dst, const int* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void spin(float* x, int iters) {  // keeps the GPU busy so later work really queues up
    float v = x[threadIdx.x];
    for (int k = 0; k < iters; k++) v = v * 0.999f + 0.001f;
    x[threadIdx.x] = v;
}

int main() {
    const int n = 4096, launches = 2000, blocks = n / 256;

    // 1. Thousands of dependent launches on the default stream: batching must keep order.
    int* d;
    CHECK(cudaMalloc(&d, n * sizeof(int)));
    CHECK(cudaMemset(d, 0, n * sizeof(int)));
    for (int k = 0; k < launches; k++) addOne<<<blocks, 256>>>(d, n);
    std::vector<int> h(n);
    CHECK(cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) if (h[i] != launches) { printf("FAIL ordering: %d at %d\n", h[i], i); return 1; }

    // 2. Two streams with async copies from pageable host memory, joined by an event.
    cudaStream_t s1, s2;
    CHECK(cudaStreamCreate(&s1));
    CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    int *a, *b;
    CHECK(cudaMalloc(&a, n * sizeof(int)));
    CHECK(cudaMalloc(&b, n * sizeof(int)));
    std::vector<int> ha(n, 5), hb(n);
    float* busy;
    CHECK(cudaMalloc(&busy, 256 * sizeof(float)));
    spin<<<1, 256, 0, s1>>>(busy, 2000000);
    static std::atomic<bool> release{false};  // holds s1 until the host has queued s2's work: no timing race
    CHECK(cudaLaunchHostFunc(s1, [](void*) { while (!release) std::this_thread::yield(); }, nullptr));
    CHECK(cudaMemcpyAsync(a, ha.data(), n * sizeof(int), cudaMemcpyHostToDevice, s1));
    for (int k = 0; k < 100; k++) addOne<<<blocks, 256, 0, s1>>>(a, n);  // a = 105
    cudaEvent_t aReady, start, stop;
    CHECK(cudaEventCreate(&aReady));
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(aReady, s1));

    CHECK(cudaEventRecord(start, s2));
    CHECK(cudaMemsetAsync(b, 0, n * sizeof(int), s2));
    for (int k = 0; k < 7; k++) addOne<<<blocks, 256, 0, s2>>>(b, n);  // b = 7
    CHECK(cudaStreamWaitEvent(s2, aReady, 0));
    addInto<<<blocks, 256, 0, s2>>>(b, a, n);  // b = 112, only correct if it waited for s1
    CHECK(cudaMemcpyAsync(hb.data(), b, n * sizeof(int), cudaMemcpyDeviceToHost, s2));
    CHECK(cudaEventRecord(stop, s2));
    if (cudaStreamQuery(s1) != cudaErrorNotReady) { printf("FAIL: s1 should still be busy\n"); return 1; }
    release = true;
    CHECK(cudaStreamSynchronize(s2));
    for (int i = 0; i < n; i++) if (hb[i] != 112) { printf("FAIL cross-stream: %d at %d\n", hb[i], i); return 1; }
    float ms = -1;
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    if (ms <= 0) { printf("FAIL: elapsed %f ms\n", ms); return 1; }

    // 3. Legacy default stream: work on it waits for blocking stream s1, no explicit sync.
    for (int k = 0; k < 10; k++) addOne<<<blocks, 256, 0, s1>>>(a, n);  // a = 115
    addInto<<<blocks, 256>>>(d, a, n);  // d = 2000 + 115
    CHECK(cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) if (h[i] != launches + 115) { printf("FAIL legacy sync: %d at %d\n", h[i], i); return 1; }

    CHECK(cudaDeviceSynchronize());
    if (cudaStreamQuery(s1) != cudaSuccess || cudaEventQuery(stop) != cudaSuccess) { printf("FAIL: queries\n"); return 1; }
    CHECK(cudaStreamDestroy(s1));
    CHECK(cudaStreamDestroy(s2));
    CHECK(cudaEventDestroy(aReady)); CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    CHECK(cudaGetLastError());
    printf("streams PASS (%d ordered launches, cross-stream event, s2 took %.2f ms)\n", launches, ms);
    return 0;
}
