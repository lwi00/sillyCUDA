// Templated kernels (type + value params, defaults, two instantiations of each),
// warp votes, atomicInc, address-space-preserving pointer casts, host callbacks.
#include <cstdio>
#include <vector>

template <typename T, int SCALE = 2>
__global__ void scale(T* out, const T* in, int n) {
    __shared__ T tile[64];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    tile[threadIdx.x] = i < n ? in[i] : T(0);
    __syncthreads();
    if (i < n) out[i] = tile[threadIdx.x] * (T)SCALE;
}

template <int BLOCK>
__global__ static void votes(unsigned* counts, const int* v) {
    unsigned i = blockIdx.x * BLOCK + threadIdx.x;
    bool odd = v[i] & 1;
    unsigned ballot = __ballot_sync(0xffffffff, odd);
    bool any = __any_sync(0xffffffff, odd), all = __all_sync(0xffffffff, odd);  // whole warp votes
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&counts[0], (unsigned)__popc(ballot));
        atomicAdd(&counts[1], any ? 1u : 0u);
        atomicAdd(&counts[2], all ? 1u : 0u);
    }
    // (unsigned int*) cast of a device pointer must stay a device pointer.
    atomicInc((unsigned int *)&counts[3], 9);
}

static void CUDART_CB done(void* flag) { *(int*)flag = 1; }

int main() {
    const int n = 1000;
    std::vector<float> hf(n), of(n);
    std::vector<int> hi(n), oi(n);
    for (int i = 0; i < n; i++) { hf[i] = i * 0.5f; hi[i] = i - 7; }
    float *df, *dfo; int *di, *dio;
    cudaMalloc(&df, n * sizeof(float)); cudaMalloc(&dfo, n * sizeof(float));
    cudaMalloc(&di, n * sizeof(int)); cudaMalloc(&dio, n * sizeof(int));
    cudaMemcpy(df, hf.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(di, hi.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    int bad = 0;

    scale<float><<<(n + 63) / 64, 64>>>(dfo, df, n);
    cudaMemcpy(of.data(), dfo, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) bad += of[i] != hf[i] * 2;
    scale<float, 3><<<(n + 63) / 64, 64>>>(dfo, df, n);
    cudaMemcpy(of.data(), dfo, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) bad += of[i] != hf[i] * 3;
    scale<int, 5><<<(n + 63) / 64, 64>>>(dio, di, n);
    cudaMemcpy(oi.data(), dio, n * sizeof(int), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) bad += oi[i] != hi[i] * 5;
    if (bad) printf("template mismatches: %d\n", bad);

    // 256 values: odd count 128; every warp mixes odd/even so any=8, all=0.
    unsigned* dc; cudaMalloc(&dc, 4 * sizeof(unsigned)); cudaMemset(dc, 0, 4 * sizeof(unsigned));
    votes<128><<<2, 128>>>(dc, di);
    unsigned c[4]; cudaMemcpy(c, dc, sizeof c, cudaMemcpyDeviceToHost);
    // atomicInc wraps at 9: 256 increments from 0 leave 256 % 10 = 6.
    if (c[0] != 128 || c[1] != 8 || c[2] != 0 || c[3] != 6) {
        printf("votes: popc=%u any=%u all=%u inc=%u\n", c[0], c[1], c[2], c[3]);
        bad++;
    }

    cudaStream_t s; cudaStreamCreate(&s);
    int flag = 0;
    scale<float><<<(n + 63) / 64, 64, 0, s>>>(dfo, df, n);
    cudaLaunchHostFunc(s, done, &flag);
    cudaStreamSynchronize(s);
    if (!flag) { printf("host callback did not run\n"); bad++; }

    printf(bad ? "FAIL\n" : "PASS\n");
    return bad != 0;
}
