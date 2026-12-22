// Device library: printf, assert, cooperative groups (block, tiles, tile
// shuffles), cub::BlockReduce, cuda::atomic_ref, fp16. ctest also checks the
// printf lines appear (PASS_REGULAR_EXPRESSION).
#include <cassert>
#include <cooperative_groups.h>
#include <cstdio>
#include <cub/cub.cuh>
#include <cuda/atomic>
#include <cuda_fp16.h>
namespace cg = cooperative_groups;

__device__ int tileSum(cg::thread_block_tile<8> t, int v) {
    for (int o = 4; o > 0; o /= 2) v += t.shfl_down(v, o);
    return v;  // valid in rank 0
}

__global__ void groups(int* tileSums, float* blockSums, int* counter) {
    cg::thread_block b = cg::this_thread_block();
    cg::thread_block_tile<8> t = cg::tiled_partition<8>(b);
    int s = tileSum(t, (int)b.thread_rank());
    if (t.thread_rank() == 0) tileSums[t.meta_group_rank()] = s;

    using BlockReduce = cub::BlockReduce<float, 96>;
    __shared__ typename BlockReduce::TempStorage tmp;
    float total = BlockReduce(tmp).Sum((float)b.thread_rank());
    if (b.thread_rank() == 0) blockSums[0] = total;
    b.sync();
    float items[2] = {(float)b.thread_rank(), -1.f};
    float mx = BlockReduce().Reduce(items, cub::Max());
    if (b.thread_rank() == 0) blockSums[1] = mx;

    cuda::atomic_ref<int> c(*counter);
    c.fetch_add(2);
    if (b.thread_rank() == 5) printf("thread %d of %u: %s %.2f\n", (int)b.thread_rank(), b.size(), "hi", 1.5f);
}

__global__ void halves(const half2* a, float* out) {
    half2 p = __hmul2(a[threadIdx.x], __float2half2_rn(2.f));
    out[threadIdx.x] = __low2float(p) + __high2float(p);
}

__global__ void checker(int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    assert(i < n);
}

int main() {
    int *dTiles, *dCounter;
    float* dSums;
    cudaMalloc(&dTiles, 12 * sizeof(int));
    cudaMalloc(&dSums, 2 * sizeof(float));
    cudaMalloc(&dCounter, sizeof(int));
    cudaMemset(dCounter, 0, sizeof(int));
    groups<<<1, 96>>>(dTiles, dSums, dCounter);
    int tiles[12], counter;
    float sums[2];
    cudaMemcpy(tiles, dTiles, sizeof tiles, cudaMemcpyDeviceToHost);
    cudaMemcpy(sums, dSums, sizeof sums, cudaMemcpyDeviceToHost);
    cudaMemcpy(&counter, dCounter, sizeof counter, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int k = 0; k < 12; k++) bad += tiles[k] != 64 * k + 28;  // ranks 8k..8k+7
    bad += sums[0] != 95 * 96 / 2;
    bad += sums[1] != 95;
    bad += counter != 192;
    if (bad) printf("groups: tile0=%d tile11=%d sum=%g max=%g counter=%d\n", tiles[0], tiles[11], sums[0], sums[1], counter);

    half2 h[4] = {half2(1.f, 2.f), half2(0.5f, 0.25f), half2(-3.f, 3.f), half2(8.f, 0.f)};
    half2* dh;
    float *dhf, hf[4];
    cudaMalloc(&dh, sizeof h);
    cudaMalloc(&dhf, sizeof hf);
    cudaMemcpy(dh, h, sizeof h, cudaMemcpyHostToDevice);
    halves<<<1, 4>>>(dh, dhf);
    cudaMemcpy(hf, dhf, sizeof hf, cudaMemcpyDeviceToHost);
    if (hf[0] != 6 || hf[1] != 1.5f || hf[2] != 0 || hf[3] != 16) {
        printf("fp16: %g %g %g %g\n", hf[0], hf[1], hf[2], hf[3]);
        bad++;
    }

    checker<<<1, 32>>>(32);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        printf("assert fired when it shouldn't\n");
        bad++;
    }
    checker<<<2, 32>>>(40);
    cudaError_t q;  // polling must surface the failure too, not report finished work as fine
    while ((q = cudaStreamQuery(0)) == cudaErrorNotReady) {}
    if (q != cudaErrorAssert) {
        printf("cudaStreamQuery: expected cudaErrorAssert, got %s\n", cudaGetErrorName(q));
        bad++;
    }
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaErrorAssert) {
        printf("expected cudaErrorAssert, got %s\n", cudaGetErrorName(e));
        bad++;
    }
    cudaGetLastError();
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad != 0;
}
