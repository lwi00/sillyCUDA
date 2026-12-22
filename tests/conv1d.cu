// 1D convolution: __constant__ filter via cudaMemcpyToSymbol, a halo tile in
// dynamic shared memory, a launch on a stream, an 8 KB __constant__ table
// (past Metal's 4 KB setBytes limit), and an invalid launch that must error.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>

const int RADIUS = 4;
const int TABLE = 2048;
__constant__ float filter[2 * RADIUS + 1];
__constant__ float table[TABLE];

__global__ void conv1d(const float* in, float* out, int n) {
    extern __shared__ float tile[];
    int gi = blockIdx.x * blockDim.x + threadIdx.x;
    int li = threadIdx.x + RADIUS;
    tile[li] = gi < n ? in[gi] : 0.0f;
    if (threadIdx.x < RADIUS) {
        int l = gi - RADIUS, r = gi + blockDim.x;
        tile[threadIdx.x] = (l >= 0 && l < n) ? in[l] : 0.0f;
        tile[li + blockDim.x] = r < n ? in[r] : 0.0f;
    }
    __syncthreads();
    if (gi < n) {
        float acc = 0.0f;
        for (int k = -RADIUS; k <= RADIUS; k++) acc += filter[k + RADIUS] * tile[li + k];
        out[gi] = acc;
    }
}

__global__ void lookup(const int* idx, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = table[idx[i] % TABLE];
}

int main() {
    const int n = 1000003;
    std::vector<float> h(n), got(n), f(2 * RADIUS + 1), tab(TABLE);
    for (int i = 0; i < n; i++) h[i] = cosf(i * 0.01f);
    for (int k = 0; k <= 2 * RADIUS; k++) f[k] = 1.0f / (1 + abs(k - RADIUS));
    for (int i = 0; i < TABLE; i++) tab[i] = i * 0.5f;
    cudaMemcpyToSymbol(filter, f.data(), f.size() * sizeof(float));
    cudaMemcpyToSymbol(table, tab.data(), tab.size() * sizeof(float));

    float *dIn, *dOut;
    cudaMalloc(&dIn, n * sizeof(float));
    cudaMalloc(&dOut, n * sizeof(float));
    cudaMemcpy(dIn, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    const int threads = 256, blocks = (n + threads - 1) / threads;
    conv1d<<<blocks, threads, (threads + 2 * RADIUS) * sizeof(float), stream>>>(dIn, dOut, n);
    cudaStreamSynchronize(stream);
    cudaMemcpy(got.data(), dOut, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) {
        double want = 0;
        for (int k = -RADIUS; k <= RADIUS; k++)
            if (i + k >= 0 && i + k < n) want += f[k + RADIUS] * h[i + k];
        if (fabs(got[i] - want) > 1e-4) { printf("FAIL conv at %d: %f vs %f\n", i, got[i], want); return 1; }
    }

    int* dIdx;
    cudaMalloc(&dIdx, n * sizeof(int));
    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) idx[i] = i * 7;
    cudaMemcpy(dIdx, idx.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    lookup<<<blocks, threads>>>(dIdx, dOut, n);
    cudaMemcpy(got.data(), dOut, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++)
        if (got[i] != tab[(i * 7) % TABLE]) { printf("FAIL lookup at %d: %f\n", i, got[i]); return 1; }

    if (cudaGetLastError() != cudaSuccess) { printf("FAIL: unexpected error\n"); return 1; }
    lookup<<<1, 4096>>>(dIdx, dOut, n);  // too many threads per block
    if (cudaGetLastError() != cudaErrorInvalidConfiguration) { printf("FAIL: bad launch not reported\n"); return 1; }

    cudaStreamDestroy(stream);
    printf("conv1d PASS (%d elements, radius %d, 8 KB constant table)\n", n, RADIUS);
    return 0;
}
