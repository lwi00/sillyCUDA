// Translator features real CUDA code leans on: file-scope typedefs/structs/enums
// used by kernels, the SharedMemory<T>() idiom, comments inside parameter lists,
// `#if 0` alternatives, math_constants.h, __saturatef, cudaMemcpyFromSymbol and
// stream-ordered allocation.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstdio>

template <class T> struct SharedMemory {
    __device__ inline operator T*() {
        extern __shared__ int __smem[];
        return (T*)__smem;
    }
};

typedef float real;
using index_t = int;
enum Op { OP_SUM = 1, OP_MAX = 2 };
struct Acc {
    real value;
    index_t count;
    __device__ void add(real v) { value += v; count++; }
};
typedef struct { real* data; index_t n; } View;  // pointer member: device address space in Metal

__constant__ float scaleTable[2];

#if 0
__device__ real pick(real a, real b) { return a; }  // dead alternative: must be ignored
#else
__device__ real pick(real a, real b) {
#if 0
    return a;
#elif SILLY_TEST_UNDEFINED_FEATURE  // #elif after a literal #if keeps its condition: false here
    return fminf(a, b);
#else
    return fmaxf(a, b);
#endif
}
#endif

template <class T>
__global__ void reduce(const T* in,   // input (with a comment, and commas)
                       Acc* out,      // one result
                       View view,     // struct by value
                       Op op)         // enum
{
    T* sdata = SharedMemory<T>();
    unsigned tid = threadIdx.x;
    sdata[tid] = tid < (unsigned)view.n ? in[tid] : 0;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = op == OP_SUM ? sdata[tid] + sdata[tid + s] : pick(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        out->value = 0;
        out->count = 0;
        out->add(sdata[0] * scaleTable[0]);
        out->add(__saturatef(CUDART_PI_F) + scaleTable[1]);  // saturate(pi) = 1
    }
}

int main() {
    const int n = 256;
    real* in;
    Acc* out;
    cudaStream_t s;
    cudaStreamCreate(&s);
    if (cudaMallocAsync(&in, n * sizeof(real), s) != cudaSuccess) { printf("FAIL cudaMallocAsync\n"); return 1; }
    cudaMallocManaged(&out, sizeof(Acc));
    real h[n];
    for (int i = 0; i < n; i++) h[i] = (real)i;
    cudaMemcpy(in, h, sizeof h, cudaMemcpyHostToDevice);
    float scales[2] = {2.0f, 0.5f}, back[2] = {};
    cudaMemcpyToSymbol(scaleTable, scales, sizeof scales);
    cudaMemcpyFromSymbol(back, scaleTable, sizeof back);
    if (back[0] != 2.0f || back[1] != 0.5f) { printf("FAIL cudaMemcpyFromSymbol\n"); return 1; }

    View v = {in, n};
    struct { Op op; float want; } cases[] = {{OP_SUM, 2.0f * 32640}, {OP_MAX, 2.0f * 255}};
    for (auto& c : cases) {
        reduce<real><<<1, n, n * sizeof(real), s>>>(in, out, v, c.op);
        cudaStreamSynchronize(s);
        if (out->count != 2 || fabsf(out->value - (c.want + 1.5f)) > 1e-3f) {
            printf("FAIL op %d: value %f count %d, want %f\n", c.op, out->value, out->count, c.want + 1.5f);
            return 1;
        }
    }
    cudaFreeAsync(in, s);
    cudaStreamSynchronize(s);
    if (cudaGetLastError() != cudaSuccess) { printf("FAIL: error\n"); return 1; }
    printf("translate_features PASS\n");
    return 0;
}
