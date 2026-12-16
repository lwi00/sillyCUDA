// A quoted header next to the .cu (no kernels in it) resolves for host code and
// its macros reach device code.
#include <cstdio>
#include "local_include.h"

__global__ void k(int* out) { out[threadIdx.x] = SCALE * OFFSET(threadIdx.x); }

int main() {
    int* out;
    cudaMallocManaged(&out, 8 * sizeof(int));
    k<<<1, 8>>>(out);
    cudaDeviceSynchronize();
    for (int i = 0; i < 8; i++)
        if (out[i] != SCALE * OFFSET(i)) return printf("FAIL out[%d] = %d\n", i, out[i]), 1;
    printf("PASS\n");
    return 0;
}
