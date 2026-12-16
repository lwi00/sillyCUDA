// CUDA IPC across two processes: the parent shares a buffer and an interprocess
// event; the child waits on the event (the parent's slow fill is still running),
// transforms the buffer and records the event; the parent then checks the data.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <spawn.h>
#include <sys/wait.h>

extern char** environ;

__global__ void slowFill(int* a, unsigned* sink, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned v = i;
    for (int k = 0; k < iters; k++) v = v * 1664525u + 1013904223u;
    sink[i] = v;
    a[i] = i;
}
__global__ void transform(int* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = 2 * a[i] + 1;
}

static const int n = 1 << 16;

static void toHex(const void* p, size_t len, char* out) {
    for (size_t i = 0; i < len; i++) sprintf(out + 2 * i, "%02x", ((const unsigned char*)p)[i]);
}
static void fromHex(const char* s, void* p, size_t len) {
    for (size_t i = 0; i < len; i++) sscanf(s + 2 * i, "%2hhx", (unsigned char*)p + i);
}
#define CHECK(x) do { cudaError_t e_ = (x); if (e_) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static int child(const char* memHex, const char* evHex) {
    cudaIpcMemHandle_t mh;
    cudaIpcEventHandle_t eh;
    fromHex(memHex, &mh, sizeof mh);
    fromHex(evHex, &eh, sizeof eh);
    int* a;
    cudaEvent_t ev;
    CHECK(cudaIpcOpenMemHandle((void**)&a, mh, cudaIpcMemLazyEnablePeerAccess));
    CHECK(cudaIpcOpenEventHandle(&ev, eh));
    if (cudaFree(a) == cudaSuccess) return printf("FAIL: cudaFree accepted an IPC mapping\n"), 1;
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CHECK(cudaStreamWaitEvent(s, ev, 0));  // the parent's fill, in the other process
    transform<<<n / 256, 256, 0, s>>>(a, n);
    CHECK(cudaEventRecord(ev, s));
    CHECK(cudaStreamSynchronize(s));
    CHECK(cudaIpcCloseMemHandle(a));
    CHECK(cudaEventDestroy(ev));
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3) return child(argv[1], argv[2]);

    int* a;
    unsigned* sink;
    cudaEvent_t ev;
    CHECK(cudaMalloc(&a, n * sizeof(int)));
    CHECK(cudaMalloc(&sink, n * sizeof(unsigned)));
    CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventInterprocess));
    cudaIpcMemHandle_t mh;
    cudaIpcEventHandle_t eh;
    CHECK(cudaIpcGetMemHandle(&mh, a));
    CHECK(cudaIpcGetEventHandle(&eh, ev));
    if (cudaIpcGetMemHandle(&mh, a + 1) == cudaSuccess) return printf("FAIL: handle for a non-base pointer\n"), 1;
    cudaEvent_t plain;
    CHECK(cudaEventCreate(&plain));
    if (cudaIpcGetEventHandle(&eh, plain) == cudaSuccess) return printf("FAIL: handle for a local event\n"), 1;
    CHECK(cudaIpcGetEventHandle(&eh, ev));

    // Over a second of GPU work in short launches (the watchdog kills long ones), so it
    // is still running when the child starts: the child reads zeros unless it waits.
    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));
    CHECK(cudaEventRecord(t0, 0));
    for (int k = 0; k < 40; k++) slowFill<<<n / 256, 256>>>(a, sink, n, 1 << 17);
    CHECK(cudaEventRecord(t1, 0));
    CHECK(cudaEventRecord(ev, 0));

    char memHex[2 * sizeof mh + 1], evHex[2 * sizeof eh + 1];
    toHex(&mh, sizeof mh, memHex);
    toHex(&eh, sizeof eh, evHex);
    char* args[] = {argv[0], memHex, evHex, nullptr};
    pid_t pid;
    if (posix_spawn(&pid, argv[0], nullptr, nullptr, args, environ)) return printf("FAIL: spawn\n"), 1;
    int status;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status)) return printf("FAIL: child exited with %d\n", status), 1;

    CHECK(cudaEventSynchronize(ev));  // the child's record of it
    float ms;
    CHECK(cudaEventElapsedTime(&ms, t0, t1));
    printf("fill took %.0f ms\n", ms);
    int* h = (int*)malloc(n * sizeof(int));
    CHECK(cudaMemcpy(h, a, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++)
        if (h[i] != 2 * i + 1) return printf("FAIL: a[%d] = %d, want %d\n", i, h[i], 2 * i + 1), 1;
    CHECK(cudaEventDestroy(ev));
    CHECK(cudaFree(a));
    cudaIpcMemHandle_t stale = mh;
    int* again;
    if (cudaIpcOpenMemHandle((void**)&again, stale, 0) == cudaSuccess) return printf("FAIL: freed memory reopened\n"), 1;
    printf("PASS\n");
    return 0;
}
