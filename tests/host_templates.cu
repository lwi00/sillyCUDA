// Template kernels launched with a host template's own parameters (k<T><<<...>>>
// inside template <class T> ...): instances come from the host template's
// instantiations (explicit calls, explicit function/class instantiation, nested
// templates). Also: user types named like Metal's reserved vectors (uint8), __align__,
// __constant__ read inside (nested) helpers, default kernel args, kernel prototypes,
// long long in device code.
#include <cuda_runtime.h>
#include <cstdio>

typedef unsigned char uint8;  // Metal reserves uint8 for an 8-wide vector
typedef struct __align__(8) { unsigned short l; unsigned short a; float x; } Packed;

template <class T, int SCALE> __global__ void fill(T* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (T)(i * SCALE);
}
__global__ void fillPacked(Packed* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { p[i].l = i; p[i].a = 2 * i; p[i].x = 0.5f * i; }
}

__constant__ float coef[4];
__constant__ int bias;
__device__ float lookup(int i) { return coef[i & 3]; }
__device__ float outer(int i) { return lookup(i) + bias; }
__global__ void useConst(float* o, int n, int shift = 5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = outer(i) + shift;
}
__global__ void later(long long* o);  // prototype: defined after main

template <class T> int run(int n) {
    T* d;
    cudaMallocManaged(&d, n * sizeof(T));
    fill<T, 3><<<(n + 63) / 64, 64>>>(d, n);
    cudaDeviceSynchronize();
    int bad = 0;
    for (int i = 0; i < n; i++) bad += d[i] != (T)(i * 3);
    cudaFree(d);
    return bad;
}
template <class T> struct Engine { int go(int n); };
template <class T> int Engine<T>::go(int n) { return run<T>(n) + run<T>(n / 2); }
template struct Engine<short>;    // explicit class instantiation
template int run<unsigned>(int);  // explicit function instantiation

int main() {
    int bad = run<float>(1000) + run<int>(77) + Engine<short>().go(100) + run<unsigned>(5) + run<uint8>(80);
    Packed* p;
    cudaMallocManaged(&p, 64 * sizeof(Packed));
    fillPacked<<<1, 64>>>(p, 64);
    cudaDeviceSynchronize();
    for (int i = 0; i < 64; i++) bad += p[i].l != i || p[i].a != 2 * i || p[i].x != 0.5f * i;
    float h[4] = {1, 2, 3, 4};
    int b = 10;
    cudaMemcpyToSymbol(coef, h, sizeof h);
    cudaMemcpyToSymbol(bias, &b, sizeof b);
    float* f;
    long long* l;
    cudaMallocManaged(&f, 64 * sizeof(float));
    cudaMallocManaged(&l, sizeof(long long));
    useConst<<<1, 64>>>(f, 64);
    later<<<1, 1>>>(l);
    cudaDeviceSynchronize();
    for (int i = 0; i < 64; i++) bad += f[i] != h[i & 3] + 15;
    bad += *l != (1ll << 40) + 7;
    if (bad || cudaGetLastError() != cudaSuccess) { printf("FAIL (%d bad)\n", bad); return 1; }
    printf("host_templates PASS\n");
    return 0;
}

__global__ void later(long long* o) { long long x = 1ll << 40; *o = x + 7; }
