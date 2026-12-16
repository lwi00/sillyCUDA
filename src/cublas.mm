// sillyCUDA cuBLAS subset. Sgemm runs on the GPU through Metal Performance
// Shaders; everything else (and Sgemm when MPS can't take it) runs on Accelerate
// as a host function on the handle's stream (cudaLaunchHostFunc), so it runs
// after earlier GPU work in that stream and before later work, as cuBLAS would.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <functional>
#include "cublas_v2.h"

struct cublasContext {
    cudaStream_t stream = nullptr;
    cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
};

namespace {

cublasStatus_t enqueue(cublasHandle_t h, std::function<void()> work) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto* job = new std::function<void()>(std::move(work));
    cudaError_t e = cudaLaunchHostFunc(h->stream, [](void* p) {
        auto* f = (std::function<void()>*)p;
        (*f)();
        delete f;
    }, job);
    if (e != cudaSuccess) {
        delete job;
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// Scalars: host mode reads them now (the caller may reuse them); device mode
// reads them when the call runs, after the GPU work that produces them.
template <typename T> std::function<T()> scalar(cublasHandle_t h, const T* p) {
    if (h->mode == CUBLAS_POINTER_MODE_DEVICE) return [p] { return *p; };
    T v = *p;
    return [v] { return v; };
}

CBLAS_TRANSPOSE op(cublasOperation_t t) { return t == CUBLAS_OP_N ? CblasNoTrans : CblasTrans; }  // real: C == T

bool bad(cublasHandle_t h, std::initializer_list<int> nonneg) {
    if (!h) return true;
    for (int v : nonneg)
        if (v < 0) return true;
    return false;
}

template <typename T, typename Gemv>
cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t trans, int m, int n, const T* alpha, const T* A, int lda,
                    const T* x, int incx, const T* beta, T* y, int incy, Gemv blas) {
    if (bad(h, {m, n}) || lda < (m > 1 ? m : 1) || !incx || !incy) return h ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = scalar(h, alpha), b = scalar(h, beta);
    return enqueue(h, [=] { blas(CblasColMajor, op(trans), m, n, a(), A, lda, x, incx, b(), y, incy); });
}

template <typename T, typename Gemm>
cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const T* alpha,
                    const T* A, int lda, const T* B, int ldb, const T* beta, T* C, int ldc, Gemm blas) {
    if (bad(h, {m, n, k}) || ldc < (m > 1 ? m : 1)) return h ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = scalar(h, alpha), b = scalar(h, beta);
    return enqueue(h, [=] { blas(CblasColMajor, op(ta), op(tb), m, n, k, a(), A, lda, B, ldb, b(), C, ldc); });
}

}  // namespace

cublasStatus_t cublasCreate(cublasHandle_t* h) {
    if (!h) return CUBLAS_STATUS_INVALID_VALUE;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return CUBLAS_STATUS_NOT_INITIALIZED;
    *h = new cublasContext;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDestroy(cublasHandle_t h) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    cudaStreamSynchronize(h->stream);  // queued calls still reference nothing of h, but finish them first anyway
    delete h;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    h->stream = s;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetStream(cublasHandle_t h, cudaStream_t* s) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    *s = h->stream;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t m) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    h->mode = m;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetPointerMode(cublasHandle_t h, cublasPointerMode_t* m) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    *m = h->mode;
    return CUBLAS_STATUS_SUCCESS;
}
const char* cublasGetStatusString(cublasStatus_t s) {
    switch (s) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

cublasStatus_t cublasSgemv(cublasHandle_t h, cublasOperation_t t, int m, int n, const float* alpha, const float* A,
                           int lda, const float* x, int incx, const float* beta, float* y, int incy) {
    return gemv(h, t, m, n, alpha, A, lda, x, incx, beta, y, incy, cblas_sgemv);
}
cublasStatus_t cublasDgemv(cublasHandle_t h, cublasOperation_t t, int m, int n, const double* alpha, const double* A,
                           int lda, const double* x, int incx, const double* beta, double* y, int incy) {
    return gemv(h, t, m, n, alpha, A, lda, x, incx, beta, y, incy, cblas_dgemv);
}
bool silly_encode(cudaStream_t st, int n, const void* const* ptrs, const size_t* sizes,
                  void (^encode)(id<MTLCommandBuffer>, NSArray<id<MTLBuffer>>*, const NSUInteger*));

// A column-major r x c matrix with leading dimension ld is, read row-major, its
// c x r transpose with rows ld floats apart. So C = op(A) op(B) is computed as
// C^T = op(B)^T op(A)^T on those row-major views, with no data movement.
static bool mpsSgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, float alpha,
                     const float* A, int lda, const float* B, int ldb, float beta, float* C, int ldc) {
    int ar = ta == CUBLAS_OP_N ? m : k, ac = ta == CUBLAS_OP_N ? k : m;  // A as stored, column-major
    int br = tb == CUBLAS_OP_N ? k : n, bc = tb == CUBLAS_OP_N ? n : k;
    if (!m || !n || !k || lda < ar || ldb < br) return false;
    const void* ptrs[] = {A, B, C};
    size_t sizes[] = {(size_t)ac * lda * 4, (size_t)bc * ldb * 4, (size_t)n * ldc * 4};
    return silly_encode(h->stream, 3, ptrs, sizes, ^(id<MTLCommandBuffer> cb, NSArray<id<MTLBuffer>>* b, const NSUInteger* off) {
        auto mat = [&](int i, int rows, int cols, int ld) {
            MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
                                                                          rowBytes:(NSUInteger)ld * 4
                                                                          dataType:MPSDataTypeFloat32];
            return [[MPSMatrix alloc] initWithBuffer:b[i] offset:off[i] descriptor:d];
        };
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:cb.device
                                                                    transposeLeft:tb != CUBLAS_OP_N
                                                                   transposeRight:ta != CUBLAS_OP_N
                                                                       resultRows:n resultColumns:m
                                                                  interiorColumns:k alpha:alpha beta:beta];
        [mm encodeToCommandBuffer:cb leftMatrix:mat(1, bc, br, ldb) rightMatrix:mat(0, ac, ar, lda)
                     resultMatrix:mat(2, n, m, ldc)];
    });
}

cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                           const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta,
                           float* C, int ldc) {
    // Device pointer mode reads alpha/beta when the call runs, which MPS can't: CPU path.
    if (h && h->mode == CUBLAS_POINTER_MODE_HOST && alpha && beta && ldc >= (m > 1 ? m : 1) &&
        mpsSgemm(h, ta, tb, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc))
        return CUBLAS_STATUS_SUCCESS;
    return gemm(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, cblas_sgemm);
}
cublasStatus_t cublasDgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                           const double* alpha, const double* A, int lda, const double* B, int ldb,
                           const double* beta, double* C, int ldc) {
    return gemm(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, cblas_dgemm);
}
cublasStatus_t cublasSaxpy(cublasHandle_t h, int n, const float* alpha, const float* x, int incx, float* y, int incy) {
    if (bad(h, {n})) return h ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = scalar(h, alpha);
    return enqueue(h, [=] { cblas_saxpy(n, a(), x, incx, y, incy); });
}
cublasStatus_t cublasDaxpy(cublasHandle_t h, int n, const double* alpha, const double* x, int incx, double* y,
                           int incy) {
    if (bad(h, {n})) return h ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_NOT_INITIALIZED;
    auto a = scalar(h, alpha);
    return enqueue(h, [=] { cblas_daxpy(n, a(), x, incx, y, incy); });
}
// Dot products into host memory block until done, like cuBLAS in host pointer mode.
template <typename T, typename Dot>
static cublasStatus_t dot(cublasHandle_t h, int n, const T* x, int incx, const T* y, int incy, T* result, Dot blas) {
    if (bad(h, {n}) || !result) return h ? CUBLAS_STATUS_INVALID_VALUE : CUBLAS_STATUS_NOT_INITIALIZED;
    cublasStatus_t s = enqueue(h, [=] { *result = blas(n, x, incx, y, incy); });
    if (s == CUBLAS_STATUS_SUCCESS && h->mode == CUBLAS_POINTER_MODE_HOST && cudaStreamSynchronize(h->stream))
        return CUBLAS_STATUS_EXECUTION_FAILED;
    return s;
}
cublasStatus_t cublasSdot(cublasHandle_t h, int n, const float* x, int incx, const float* y, int incy, float* r) {
    return dot(h, n, x, incx, y, incy, r, cblas_sdot);
}
cublasStatus_t cublasDdot(cublasHandle_t h, int n, const double* x, int incx, const double* y, int incy, double* r) {
    return dot(h, n, x, incx, y, incy, r, cblas_ddot);
}
