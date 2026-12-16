// cuBLAS subset: column-major gemv/gemm/axpy/dot against naive loops, ordered
// after a kernel on the same stream.
#include <cstdio>
#include <cmath>
#include <cublas_v2.h>

__global__ void fill(float* x, int n, float base) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = base + i;
}

#define CHECK(x) do { if ((x) != 0) { printf("FAIL %s\n", #x); return 1; } } while (0)

int main() {
    const int m = 37, n = 23, k = 11;
    float *A, *B, *C, *x, *y;
    double *dA, *dx, *dy;
    cudaMallocManaged(&A, m * k * sizeof(float));
    cudaMallocManaged(&B, k * n * sizeof(float));
    cudaMallocManaged(&C, m * n * sizeof(float));
    cudaMallocManaged(&x, k * sizeof(float));
    cudaMallocManaged(&y, m * sizeof(float));
    cudaMallocManaged(&dA, m * n * sizeof(double));
    cudaMallocManaged(&dx, m * sizeof(double));
    cudaMallocManaged(&dy, n * sizeof(double));
    for (int i = 0; i < m * k; i++) A[i] = (i % 13) - 6;
    for (int i = 0; i < k * n; i++) B[i] = (i % 7) * 0.5f;
    for (int i = 0; i < m * n; i++) { C[i] = 1; dA[i] = (i % 5) - 2.0; }
    for (int i = 0; i < m; i++) { y[i] = 2; dx[i] = 1.0 / (i + 1); }
    for (int i = 0; i < n; i++) dy[i] = 3;

    cudaStream_t s;
    cudaStreamCreate(&s);
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    CHECK(cublasSetStream(h, s));
    fill<<<1, 32, 0, s>>>(x, k, 1.0f);  // x = 1..k, written by the GPU just before gemv reads it

    float alpha = 2, beta = 0.5f;
    CHECK(cublasSgemv(h, CUBLAS_OP_N, m, k, &alpha, A, m, x, 1, &beta, y, 1));               // y = 2Ax + y/2
    CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, A, m, B, k, &beta, C, m)); // C = 2AB + C/2
    double one = 1, zero = 0;
    CHECK(cublasDgemv(h, CUBLAS_OP_T, m, n, &one, dA, m, dx, 1, &zero, dy, 1));              // dy = dA^T dx
    float three = 3, dot;
    CHECK(cublasSaxpy(h, m, &three, y, 1, y, 1));                                            // y *= 4
    CHECK(cublasSdot(h, k, x, 1, x, 1, &dot));                                               // sum i^2, synchronous
    cudaStreamSynchronize(s);

    for (int i = 0; i < m; i++) {
        float want = 0;
        for (int j = 0; j < k; j++) want += A[i + j * m] * (j + 1.0f);
        want = 4 * (2 * want + 1);
        if (y[i] != want) return printf("FAIL gemv/axpy y[%d] = %g, want %g\n", i, y[i], want), 1;
    }
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float want = 0;
            for (int l = 0; l < k; l++) want += A[i + l * m] * B[l + j * k];
            want = 2 * want + 0.5f;
            if (fabsf(C[i + j * m] - want) > 1e-4f) return printf("FAIL gemm C(%d,%d) = %g, want %g\n", i, j, C[i + j * m], want), 1;
        }
    for (int j = 0; j < n; j++) {
        double want = 0;
        for (int i = 0; i < m; i++) want += dA[i + j * m] * dx[i];
        if (fabs(dy[j] - want) > 1e-12) return printf("FAIL dgemv dy[%d] = %g, want %g\n", j, dy[j], want), 1;
    }
    if (dot != k * (k + 1) * (2 * k + 1) / 6) return printf("FAIL dot = %g\n", dot), 1;
    if (cublasSgemv(h, CUBLAS_OP_N, -1, k, &alpha, A, m, x, 1, &beta, y, 1) != CUBLAS_STATUS_INVALID_VALUE)
        return printf("FAIL: negative m accepted\n"), 1;
    CHECK(cublasDestroy(h));
    printf("PASS\n");
    return 0;
}
