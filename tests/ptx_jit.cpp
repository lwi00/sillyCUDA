// PTX JIT: cuModuleLoadDataEx translates PTX to Metal. Launched through both
// cuLaunchKernel and the legacy cuParamSet*/cuLaunchGrid API.
#include <cstdio>
#include <cstring>
#include "cuda.h"

#define CHECK(x) do { CUresult r_ = (x); if (r_) { printf("FAIL %s: %d\n", #x, r_); return 1; } } while (0)

// Per-block sums of in[0..n): bounds check by predicated branch, a tree
// reduction in shared memory (addressed by register and by symbol), and a
// size_t (u64 value, not pointer) parameter.
static const char* kPtx = R"(
.version 7.0
.target sm_50
.address_size 64
.shared .align 4 .b8 sdata[256];
.visible .entry blocksum(
    .param .u64 out_p,
    .param .u64 in_p,
    .param .u64 n_p
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<10>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<16>;
    ld.param.u64 %rd1, [out_p];
    ld.param.u64 %rd2, [in_p];
    ld.param.u64 %rd3, [n_p];
    cvta.to.global.u64 %rd4, %rd1;
    cvta.to.global.u64 %rd5, %rd2;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mad.lo.s32 %r4, %r2, %r3, %r1;
    cvt.u64.u32 %rd6, %r4;
    setp.lt.u64 %p1, %rd6, %rd3;
    mov.f32 %f1, 0f00000000;
    @!%p1 bra $L_store;
    mul.wide.u32 %rd7, %r4, 4;
    add.s64 %rd8, %rd5, %rd7;
    ld.global.u32 %r5, [%rd8];
    cvt.rn.f32.s32 %f1, %r5;
$L_store:
    selp.f32 %f1, %f1, 0f00000000, %p1;
    mov.u64 %rd9, sdata;
    mul.wide.u32 %rd10, %r1, 4;
    add.s64 %rd11, %rd9, %rd10;
    st.shared.f32 [%rd11], %f1;
    bar.sync 0;
    shr.u32 %r6, %r3, 1;
$L_loop:
    setp.ge.u32 %p2, %r1, %r6;
    @%p2 bra $L_skip;
    shl.b32 %r7, %r6, 2;
    cvt.u64.u32 %rd12, %r7;
    add.s64 %rd13, %rd11, %rd12;
    ld.shared.f32 %f2, [%rd13];
    ld.shared.f32 %f3, [%rd11+0];
    add.f32 %f4, %f3, %f2;
    st.shared.f32 [%rd11], %f4;
$L_skip:
    bar.sync 0;
    shr.u32 %r6, %r6, 1;
    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra $L_loop;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra $L_done;
    ld.shared.f32 %f5, [sdata];
    mul.wide.u32 %rd14, %r2, 4;
    add.s64 %rd15, %rd4, %rd14;
    st.global.f32 [%rd15], %f5;
$L_done:
    ret;
}
)";

static const char* kBadPtx = R"(
.version 7.0
.target sm_50
.address_size 64
.visible .entry bad(.param .u64 p)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<2>;
    ld.param.u64 %rd1, [p];
    atom.global.add.u32 %r1, [%rd1], 1;
    ret;
}
)";

int main() {
    const int n = 1000, threads = 64, blocks = (n + threads - 1) / threads;
    CUdevice dev;
    CUcontext ctx;
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&dev, 0));
    CHECK(cuCtxCreate(&ctx, nullptr, 0, dev));

    char info[256] = "x", error[256] = "";
    CUjit_option opts[] = {CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER,
                           CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* vals[] = {info, (void*)sizeof info, error, (void*)sizeof error};
    CUmodule bad;
    if (cuModuleLoadDataEx(&bad, kBadPtx, 4, opts, vals) != CUDA_ERROR_INVALID_PTX || !strstr(error, "atom"))
        return printf("FAIL: bad PTX not rejected with a log (\"%s\")\n", error), 1;

    CUmodule mod;
    CHECK(cuModuleLoadDataEx(&mod, kPtx, 4, opts, vals));
    if (info[0] || error[0]) return printf("FAIL: logs \"%s\" / \"%s\"\n", info, error), 1;
    CUfunction f;
    CHECK(cuModuleGetFunction(&f, mod, "blocksum"));

    int in[n];
    float want[blocks] = {};
    for (int i = 0; i < n; i++) {
        in[i] = i % 7 - 3;
        want[i / threads] += (float)in[i];
    }
    CUdeviceptr din, dout;
    CHECK(cuMemAlloc(&din, sizeof in));
    CHECK(cuMemAlloc(&dout, sizeof want));
    CHECK(cuMemcpyHtoD(din, in, sizeof in));

    for (int legacy = 0; legacy < 2; legacy++) {
        CHECK(cuMemsetD8(dout, 0xff, sizeof want));
        size_t count = n;
        if (legacy) {
            CHECK(cuParamSetv(f, 0, &dout, 8));
            CHECK(cuParamSetv(f, 8, &din, 8));
            CHECK(cuParamSetv(f, 16, &count, 8));
            CHECK(cuParamSetSize(f, 24));
            CHECK(cuFuncSetBlockShape(f, threads, 1, 1));
            CHECK(cuLaunchGrid(f, blocks, 1));
        } else {
            void* params[] = {&dout, &din, &count};
            CHECK(cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, nullptr, params, nullptr));
        }
        float got[blocks];
        CHECK(cuMemcpyDtoH(got, dout, sizeof got));
        for (int b = 0; b < blocks; b++)
            if (got[b] != want[b]) return printf("FAIL (%s): block %d = %g, want %g\n", legacy ? "legacy" : "cuLaunchKernel", b, got[b], want[b]), 1;
    }
    CHECK(cuModuleUnload(mod));
    printf("PASS\n");
    return 0;
}
