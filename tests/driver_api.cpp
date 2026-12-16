#include <unistd.h>
// Driver API and NVRTC: load a module, launch with kernelParams and with a
// packed `extra` buffer, compile a kernel at run time.
#include <cstddef>
#include <cstdio>
#include <cstring>
#include "cuda.h"
#include "nvrtc.h"

#define CHECK(x) do { CUresult r_ = (x); if (r_) { printf("FAIL %s: %d\n", #x, r_); return 1; } } while (0)

static const char* kRuntimeSrc = R"(
__device__ int blockMax(int v) {  // static __shared__ state with a return value
    static __shared__ int best;
    if (threadIdx.x == 0) best = 0;
    __syncthreads();
    atomicMax(&best, v);
    __syncthreads();
    return best;
}
extern "C" __global__ void maxes(int* out, const int* in) {
    int m = blockMax(in[blockIdx.x * blockDim.x + threadIdx.x]);
    if (threadIdx.x == 0) out[blockIdx.x] = m;
}
)";

int main(int, char** argv) {
    const int n = 256;
    CUdevice dev;
    CUcontext ctx;
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&dev, 0));
    CHECK(cuCtxCreate(&ctx, nullptr, 0, dev));

    CUmodule mod;
    CHECK(cuModuleLoad(&mod, argv[1]));
    CUfunction scale, sums, missing;
    CHECK(cuModuleGetFunction(&scale, mod, "scale"));
    CHECK(cuModuleGetFunction(&sums, mod, "sums"));
    if (cuModuleGetFunction(&missing, mod, "nope") != CUDA_ERROR_NOT_FOUND) return printf("FAIL lookup\n"), 1;

    float hx[n], hy[n], hs[8] = {};
    for (int i = 0; i < n; i++) hx[i] = (float)i;
    CUdeviceptr x, y, s;
    CHECK(cuMemAlloc(&x, sizeof hx));
    CHECK(cuMemAlloc(&y, sizeof hy));
    CHECK(cuMemAlloc(&s, sizeof hs));
    CHECK(cuMemcpyHtoD(x, hx, sizeof hx));
    CHECK(cuMemsetD8(s, 0, sizeof hs));

    float a = 3;
    int count = n;
    void* params[] = {&y, &x, &a, &count};
    CHECK(cuLaunchKernel(scale, 2, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr));
    CHECK(cuMemcpyDtoH(hy, y, sizeof hy));
    for (int i = 0; i < n; i++)
        if (hy[i] != 3.0f * i) return printf("FAIL scale[%d] = %g\n", i, hy[i]), 1;

    // Packed like nvcc: each param at its natural alignment (char, then a 16-byte float4).
    struct { CUdeviceptr out, in; char tag; alignas(16) float unused[4]; size_t stride; } packed = {s, x, 5, {}, 2};
    static_assert(offsetof(decltype(packed), unused) == 32 && sizeof packed == 64, "CUDA layout");
    size_t size = sizeof packed;
    void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &packed, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
    CHECK(cuLaunchKernel(sums, 4, 1, 1, 64, 1, 1, 0, nullptr, nullptr, extra));
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH(hs, s, sizeof hs));
    for (int b = 0; b < 4; b++) {  // block b sums 64b .. 64b+63, plus tag
        float want = 64.0f * 64 * b + 63 * 64 / 2 + 5;
        if (hs[2 * b] != want || hs[2 * b + 1] != 0) return printf("FAIL sums[%d] = %g, want %g\n", b, hs[2 * b], want), 1;
    }

    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, kRuntimeSrc, "maxes.cu", 0, nullptr, nullptr) ||
        nvrtcCompileProgram(prog, 0, nullptr)) {
        size_t len;
        nvrtcGetProgramLogSize(prog, &len);
        char log[4096] = {};
        nvrtcGetProgramLog(prog, len < sizeof log ? log : log);
        return printf("FAIL nvrtc: %s\n", log), 1;
    }
    // Program names are application data: one with shell syntax must compile and run nothing.
    nvrtcProgram evil;
    unlink("sillycuda_pwned");
    if (nvrtcCreateProgram(&evil, kRuntimeSrc, "a'; touch sillycuda_pwned; echo '", 0, nullptr, nullptr) ||
        nvrtcCompileProgram(evil, 0, nullptr) || access("sillycuda_pwned", F_OK) == 0)
        return printf("FAIL nvrtc program name reached a shell\n"), 1;
    nvrtcDestroyProgram(&evil);
    size_t cubinSize;
    nvrtcGetCUBINSize(prog, &cubinSize);
    char* cubin = new char[cubinSize];
    nvrtcGetCUBIN(prog, cubin);
    nvrtcDestroyProgram(&prog);
    CUmodule rtmod;
    CUfunction maxes;
    CHECK(cuModuleLoadData(&rtmod, cubin));
    delete[] cubin;
    CHECK(cuModuleGetFunction(&maxes, rtmod, "maxes"));
    int hin[n], hout[4];
    for (int i = 0; i < n; i++) hin[i] = (i * 37) % 101;
    CUdeviceptr in, out;
    CHECK(cuMemAlloc(&in, sizeof hin));
    CHECK(cuMemAlloc(&out, sizeof hout));
    CHECK(cuMemcpyHtoD(in, hin, sizeof hin));
    void* mparams[] = {&out, &in};
    CHECK(cuLaunchKernel(maxes, 4, 1, 1, 64, 1, 1, 0, nullptr, mparams, nullptr));
    CHECK(cuMemcpyDtoH(hout, out, sizeof hout));
    for (int b = 0; b < 4; b++) {
        int want = 0;
        for (int i = 0; i < 64; i++) want = hin[64 * b + i] > want ? hin[64 * b + i] : want;
        if (hout[b] != want) return printf("FAIL maxes[%d] = %d, want %d\n", b, hout[b], want), 1;
    }

    CHECK(cuModuleUnload(rtmod));
    CHECK(cuModuleUnload(mod));
    CHECK(cuCtxDestroy(ctx));
    printf("PASS\n");
    return 0;
}
