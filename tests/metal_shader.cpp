// Run a hand-written .metal shader through the sillyCUDA backend.
#include "cuda_runtime.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s shader.metal\n", argv[0]); return 2; }
    std::ifstream f(argv[1]);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string src = ss.str();
    silly_kernel k{src.c_str(), "vadd"};

    const unsigned n = 1000;
    std::vector<float> a(n), b(n), c(n);
    for (unsigned i = 0; i < n; i++) { a[i] = i; b[i] = 1000.0f - i; }
    float *da, *db, *dc;
    cudaMalloc(&da, n * 4); cudaMalloc(&db, n * 4); cudaMalloc(&dc, n * 4);
    cudaMemcpy(da, a.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), n * 4, cudaMemcpyHostToDevice);

    silly_launch(k, dim3((n + 255) / 256), dim3(256), 0, 0,
                 {silly_arg::of<const float*>(da), silly_arg::of<const float*>(db),
                  silly_arg::of<float*>(dc), silly_arg::of<unsigned>(n)});
    cudaMemcpy(c.data(), dc, n * 4, cudaMemcpyDeviceToHost);
    if (cudaGetLastError() != cudaSuccess) { printf("FAIL: launch error\n"); return 1; }
    for (unsigned i = 0; i < n; i++)
        if (c[i] != 1000.0f) { printf("FAIL at %u: %f\n", i, c[i]); return 1; }
    printf("metal_shader PASS (%u elements)\n", n);
    return 0;
}
