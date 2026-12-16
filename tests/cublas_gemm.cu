// cublasSgemm on the GPU (MPS): every transpose combination, non-square sizes,
// padded leading dimensions, sub-matrix offsets, alpha/beta, ordering with
// kernels on the same stream, plain host pointers, and device pointer mode.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if ((x) != CUBLAS_STATUS_SUCCESS) { printf("FAIL %s\n", #x); return 1; } } while (0)

__global__ void scale(float* p, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] *= s;
}

// Column-major element (r, c) of op(X), X stored with leading dimension ld.
static float at(const float* X, int ld, cublasOperation_t t, int r, int c) {
    return t == CUBLAS_OP_N ? X[r + c * ld] : X[c + r * ld];
}

int main() {
    const int m = 37, n = 29, k = 53, pad = 3, off = 5;  // odd sizes, padded ld, offset base pointers
    const float alpha = 1.5f, beta = -0.5f;
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    cudaStream_t s;
    cudaStreamCreate(&s);
    CHECK(cublasSetStream(h, s));
    int fails = 0;
    for (int mode = 0; mode < 3; mode++) {  // 0: cudaMalloc, 1: malloc'd host memory, 2: device pointer mode
        for (cublasOperation_t ta : {CUBLAS_OP_N, CUBLAS_OP_T})
            for (cublasOperation_t tb : {CUBLAS_OP_N, CUBLAS_OP_T}) {
                int ar = ta == CUBLAS_OP_N ? m : k, ac = ta == CUBLAS_OP_N ? k : m;
                int br = tb == CUBLAS_OP_N ? k : n, bc = tb == CUBLAS_OP_N ? n : k;
                int lda = ar + pad, ldb = br + pad, ldc = m + pad;
                size_t na = off + (size_t)lda * ac, nb = off + (size_t)ldb * bc, nc = off + (size_t)ldc * n;
                std::vector<float> hA(na), hB(nb), hC(nc);
                for (size_t i = 0; i < na; i++) hA[i] = ((i * 37) % 101) / 101.0f - 0.5f;
                for (size_t i = 0; i < nb; i++) hB[i] = ((i * 53) % 89) / 89.0f - 0.5f;
                for (size_t i = 0; i < nc; i++) hC[i] = ((i * 11) % 17) / 17.0f;
                float *A, *B, *C;
                if (mode == 1) {
                    A = new float[na]; B = new float[nb]; C = new float[nc];
                } else {
                    cudaMalloc(&A, na * 4); cudaMalloc(&B, nb * 4); cudaMalloc(&C, nc * 4);
                }
                // A is uploaded at half scale and doubled by a kernel on the same stream:
                // the GEMM is only right if it runs after that kernel.
                std::vector<float> half(hA);
                for (float& v : half) v *= 0.5f;
                cudaMemcpy(A, half.data(), na * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(B, hB.data(), nb * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(C, hC.data(), nc * 4, cudaMemcpyHostToDevice);
                scale<<<(na + 255) / 256, 256, 0, s>>>(A, na, 2.0f);
                float* dScalars = nullptr;
                if (mode == 2) {
                    float sc[2] = {alpha, beta};
                    cudaMalloc(&dScalars, 8);
                    cudaMemcpy(dScalars, sc, 8, cudaMemcpyHostToDevice);
                    CHECK(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE));
                    CHECK(cublasSgemm(h, ta, tb, m, n, k, dScalars, A + off, lda, B + off, ldb, dScalars + 1, C + off, ldc));
                    CHECK(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST));
                } else {
                    CHECK(cublasSgemm(h, ta, tb, m, n, k, &alpha, A + off, lda, B + off, ldb, &beta, C + off, ldc));
                }
                scale<<<(nc + 255) / 256, 256, 0, s>>>(C, nc, 3.0f);  // must see the GEMM's result
                std::vector<float> got(nc);
                cudaMemcpyAsync(got.data(), C, nc * 4, cudaMemcpyDeviceToHost, s);
                cudaStreamSynchronize(s);

                const float *a = hA.data() + off, *b = hB.data() + off;
                for (size_t i = 0; i < nc; i++) {
                    size_t j = i < (size_t)off ? 0 : i - off;
                    int r = j % ldc, c = j / ldc;
                    double want = hC[i];  // outside the m x n window: untouched (then scaled)
                    if (i >= (size_t)off && r < m) {
                        double acc = 0;
                        for (int p = 0; p < k; p++) acc += (double)at(a, lda, ta, r, p) * at(b, ldb, tb, p, c);
                        want = alpha * acc + beta * hC[i];
                    }
                    want *= 3;
                    if (fabs(got[i] - want) > 1e-3 * (1 + fabs(want))) {
                        printf("FAIL mode %d op(%c,%c) at %zu: %f vs %f\n", mode, ta == CUBLAS_OP_N ? 'N' : 'T',
                               tb == CUBLAS_OP_N ? 'N' : 'T', i, got[i], want);
                        fails++;
                        break;
                    }
                }
                if (mode == 1) {
                    delete[] A; delete[] B; delete[] C;
                } else {
                    cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(dScalars);
                }
            }
    }
    CHECK(cublasDestroy(h));
    if (fails || cudaGetLastError() != cudaSuccess) return 1;
    printf("cublas_gemm PASS (4 transpose cases x cudaMalloc / host memory / device pointer mode)\n");
    return 0;
}
