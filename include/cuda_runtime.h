// sillyCUDA: the subset of the CUDA runtime API we implement on Metal.
#pragma once
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <type_traits>

// Device-side qualifiers mean nothing to the host compiler; sillycc handles them.
#define __global__
#define __device__
#define __host__
#define __constant__
#define __forceinline__ inline
#define CUDART_VERSION 12000
#define CUDART_CB
// The real headers' include guards; NVIDIA's helper_cuda.h keys features off them.
#define __CUDA_RUNTIME_H__
#define __DRIVER_TYPES_H__

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorInvalidKernelImage = 200,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorNotReady = 600,
    cudaErrorLaunchFailure = 719,
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost,
    cudaMemcpyHostToDevice,
    cudaMemcpyDeviceToHost,
    cudaMemcpyDeviceToDevice,
    cudaMemcpyDefault,
};

// Each stream is its own Metal queue; stream 0 is the legacy default stream,
// which waits for (and is waited on by) every blocking stream.
typedef struct CUstream_st* cudaStream_t;
#define cudaStreamDefault 0x0
#define cudaStreamNonBlocking 0x1
#define cudaEventDefault 0x0
#define cudaEventBlockingSync 0x1
#define cudaEventDisableTiming 0x2
typedef struct CUevent_st* cudaEvent_t;

cudaError_t cudaMalloc(void** ptr, size_t size);
template <class T> cudaError_t cudaMalloc(T** ptr, size_t size) { return cudaMalloc((void**)ptr, size); }
// Apple Silicon memory is unified: managed == device.
template <class T> cudaError_t cudaMallocManaged(T** ptr, size_t size, unsigned = 1) { return cudaMalloc((void**)ptr, size); }
cudaError_t cudaFree(void* ptr);
// Pinned host memory is just more unified memory.
template <class T> cudaError_t cudaMallocHost(T** ptr, size_t size) { return cudaMalloc((void**)ptr, size); }
template <class T> cudaError_t cudaMallocHost(T** ptr, size_t size, unsigned) { return cudaMalloc((void**)ptr, size); }
template <class T> cudaError_t cudaHostAlloc(T** ptr, size_t size, unsigned) { return cudaMalloc((void**)ptr, size); }
inline cudaError_t cudaFreeHost(void* ptr) { return cudaFree(ptr); }
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = 0);
cudaError_t cudaMemset(void* ptr, int value, size_t count);
cudaError_t cudaMemsetAsync(void* ptr, int value, size_t count, cudaStream_t stream = 0);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaDeviceReset();
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();
const char* cudaGetErrorString(cudaError_t err);

// Exactly one device: the Apple GPU. Fields Metal can't report are best guesses.
enum cudaComputeMode { cudaComputeModeDefault, cudaComputeModeExclusive, cudaComputeModeProhibited,
                       cudaComputeModeExclusiveProcess };
struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem, sharedMemPerBlock, totalConstMem, memPitch, sharedMemPerMultiprocessor;
    int regsPerBlock, regsPerMultiprocessor, warpSize, maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3];
    int clockRate, memoryClockRate, memoryBusWidth, l2CacheSize, persistingL2CacheMaxSize;
    int major, minor, multiProcessorCount, maxThreadsPerMultiProcessor, computeMode;
    int integrated, canMapHostMemory, unifiedAddressing, managedMemory, concurrentManagedAccess,
        pageableMemoryAccess, concurrentKernels, deviceOverlap, asyncEngineCount, cooperativeLaunch,
        kernelExecTimeoutEnabled, ECCEnabled, tccDriver, pciBusID, pciDeviceID, pciDomainID;
};
enum cudaDeviceAttr {
    cudaDevAttrMaxThreadsPerBlock = 1, cudaDevAttrMaxBlockDimX = 2, cudaDevAttrMaxBlockDimY = 3,
    cudaDevAttrMaxBlockDimZ = 4, cudaDevAttrMaxGridDimX = 5, cudaDevAttrMaxGridDimY = 6, cudaDevAttrMaxGridDimZ = 7,
    cudaDevAttrMaxSharedMemoryPerBlock = 8, cudaDevAttrTotalConstantMemory = 9, cudaDevAttrWarpSize = 10,
    cudaDevAttrMaxPitch = 11, cudaDevAttrMaxRegistersPerBlock = 12, cudaDevAttrClockRate = 13,
    cudaDevAttrMultiProcessorCount = 16, cudaDevAttrIntegrated = 18, cudaDevAttrCanMapHostMemory = 19,
    cudaDevAttrComputeMode = 20, cudaDevAttrConcurrentKernels = 31, cudaDevAttrMaxThreadsPerMultiProcessor = 39,
    cudaDevAttrAsyncEngineCount = 40, cudaDevAttrUnifiedAddressing = 41, cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76, cudaDevAttrGpuOverlap = 15, cudaDevAttrPageableMemoryAccess = 88, cudaDevAttrManagedMemory = 83, cudaDevAttrConcurrentManagedAccess = 89,
};
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device);
const char* cudaGetErrorName(cudaError_t err);
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = CUDART_VERSION; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = CUDART_VERSION; return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t* free, size_t* total);
cudaError_t cudaDeviceCanAccessPeer(int* canAccess, int device, int peerDevice);
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaErrorInvalidDevice; }
inline cudaError_t cudaDeviceDisablePeerAccess(int) { return cudaErrorInvalidDevice; }

// CUDA's headers give host code these min/max overloads.
#define SILLY_MINMAX(T) \
    inline T min(T a, T b) { return a < b ? a : b; } \
    inline T max(T a, T b) { return a > b ? a : b; }
SILLY_MINMAX(int) SILLY_MINMAX(unsigned) SILLY_MINMAX(long) SILLY_MINMAX(unsigned long)
SILLY_MINMAX(long long) SILLY_MINMAX(unsigned long long) SILLY_MINMAX(float) SILLY_MINMAX(double)
#undef SILLY_MINMAX
inline unsigned min(int a, unsigned b) { return min((unsigned)a, b); }
inline unsigned min(unsigned a, int b) { return min(a, (unsigned)b); }
inline unsigned max(int a, unsigned b) { return max((unsigned)a, b); }
inline unsigned max(unsigned a, int b) { return max(a, (unsigned)b); }

// Host memory is GPU-visible as-is: registration and mapping are no-ops.
#define cudaHostAllocDefault 0x0
#define cudaHostAllocPortable 0x1
#define cudaHostAllocMapped 0x2
#define cudaHostAllocWriteCombined 0x4
#define cudaHostRegisterDefault 0x0
#define cudaHostRegisterPortable 0x1
#define cudaHostRegisterMapped 0x2
#define cudaDeviceScheduleAuto 0x0
#define cudaDeviceScheduleSpin 0x1
#define cudaDeviceScheduleYield 0x2
#define cudaDeviceScheduleBlockingSync 0x4
#define cudaDeviceMapHost 0x8
#define cudaMemAttachGlobal 0x1
#define cudaMemAttachHost 0x2
#define cudaMemAttachSingle 0x4
#define cudaCpuDeviceId (-1)
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
template <class T> cudaError_t cudaHostGetDevicePointer(T** dev, void* host, unsigned) { *dev = (T*)host; return cudaSuccess; }
inline cudaError_t cudaSetDeviceFlags(unsigned) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceFlags(unsigned* f) { *f = cudaDeviceMapHost; return cudaSuccess; }
inline cudaError_t cudaStreamAttachMemAsync(cudaStream_t, void*, size_t = 0, unsigned = cudaMemAttachSingle) { return cudaSuccess; }
inline cudaError_t cudaMemPrefetchAsync(const void*, size_t, int, cudaStream_t = 0) { return cudaSuccess; }

inline cudaError_t cudaProfilerStart() { return cudaSuccess; }
inline cudaError_t cudaProfilerStop() { return cudaSuccess; }

cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);

// __constant__ symbols are host globals; kernels get a snapshot at launch.
template <class T> cudaError_t cudaMemcpyToSymbol(T& sym, const void* src, size_t count, size_t offset = 0,
                                                  cudaMemcpyKind = cudaMemcpyHostToDevice) {
    if (offset + count > sizeof(T)) return cudaErrorInvalidValue;
    memcpy((char*)&sym + offset, src, count);
    return cudaSuccess;
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags);
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithFlags(s, cudaStreamDefault); }
cudaError_t cudaStreamSynchronize(cudaStream_t s);
cudaError_t cudaStreamQuery(cudaStream_t s);
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned flags = 0);
cudaError_t cudaStreamDestroy(cudaStream_t s);
// Host callbacks run after the stream's earlier work; later work waits for them.
typedef void (*cudaHostFn_t)(void* userData);
typedef void (*cudaStreamCallback_t)(cudaStream_t stream, cudaError_t status, void* userData);
cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void* userData);
cudaError_t cudaStreamAddCallback(cudaStream_t s, cudaStreamCallback_t cb, void* userData, unsigned flags);

cudaError_t cudaEventCreate(cudaEvent_t* e);
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return cudaEventCreate(e); }
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = 0);
cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaEventQuery(cudaEvent_t e);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventDestroy(cudaEvent_t e);

// ---- internals used by code generated by tools/sillycc.py ----
struct silly_kernel {
    const char* msl;   // Metal Shading Language source
    const char* name;  // kernel function name
    const unsigned char* lib = nullptr;  // precompiled .metallib (optional, preferred)
    size_t lib_size = 0;
    void* pso = nullptr;  // cached MTLComputePipelineState
};

struct silly_arg {
    const void* p;
    size_t size;
    bool is_ptr;
    // T is the kernel's declared param type, so args convert like a real CUDA launch.
    template <class T> static silly_arg of(const T& v) { return {&v, sizeof(T), std::is_pointer<T>::value}; }
    // A __constant__ symbol, passed by value.
    template <class T> static silly_arg sym(const T& v) { return {&v, sizeof(T), false}; }
};

void silly_launch(silly_kernel& k, dim3 grid, dim3 block, size_t shared_bytes, cudaStream_t stream,
                  std::initializer_list<silly_arg> args);
