// sillyCUDA: the subset of the CUDA runtime API we implement on Metal.
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <initializer_list>
#include <type_traits>
#include <sys/types.h>  // uint, ushort: glibc gives CUDA code these on Linux
#include "vector_types.h"
#include "math_functions.h"

// Device-side qualifiers mean nothing to the host compiler; sillycc handles them.
#define __global__
#define __device__
#define __align__(n) alignas(n)
#define __grid_constant__
#define __host__
#define __constant__
#define __shared__  // only in device code the translator leaves on the host (e.g. struct methods), never run there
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
    cudaErrorInvalidGraphicsContext = 219,
    cudaErrorAlreadyMapped = 208,
    cudaErrorNotMapped = 211,
    cudaErrorInvalidDeviceFunction = 98,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorMapBufferObjectFailed = 205,
    cudaErrorNotReady = 600,
    cudaErrorAssert = 710,
    cudaErrorLaunchFailure = 719,
    cudaErrorCooperativeLaunchTooLarge = 720,
    cudaErrorNotSupported = 801,
};
typedef cudaError_t cudaError;  // CUDA's enum name; cudaError_t is its typedef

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
// Stream-ordered allocation: Metal has no pools, so these are plain allocations.
// Freeing early is safe: in-flight command buffers keep their buffers alive.
typedef struct sillyMemPool* cudaMemPool_t;
enum cudaMemPoolAttr {
    cudaMemPoolReuseFollowEventDependencies = 1, cudaMemPoolReuseAllowOpportunistic = 2,
    cudaMemPoolReuseAllowInternalDependencies = 3, cudaMemPoolAttrReleaseThreshold = 4,
    cudaMemPoolAttrReservedMemCurrent = 5, cudaMemPoolAttrReservedMemHigh = 6,
    cudaMemPoolAttrUsedMemCurrent = 7, cudaMemPoolAttrUsedMemHigh = 8,
};
inline cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t) { return cudaMalloc(p, n); }
template <class T> cudaError_t cudaMallocAsync(T** p, size_t n, cudaStream_t s) { return cudaMallocAsync((void**)p, n, s); }
inline cudaError_t cudaMallocFromPoolAsync(void** p, size_t n, cudaMemPool_t, cudaStream_t) { return cudaMalloc(p, n); }
inline cudaError_t cudaFreeAsync(void* p, cudaStream_t) { return cudaFree(p); }
inline cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool, int) { *pool = (cudaMemPool_t)1; return cudaSuccess; }
inline cudaError_t cudaDeviceGetMemPool(cudaMemPool_t* pool, int) { *pool = (cudaMemPool_t)1; return cudaSuccess; }
inline cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t, cudaMemPoolAttr, void*) { return cudaSuccess; }
inline cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t, cudaMemPoolAttr, void* v) {
    *(unsigned long long*)v = 0;
    return cudaSuccess;
}
inline cudaError_t cudaMemPoolTrimTo(cudaMemPool_t, size_t) { return cudaSuccess; }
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
    int maxTexture1D, maxTexture1DLayered[2], maxTexture2D[2], maxTexture2DLayered[3], maxTexture3D[3];
    size_t textureAlignment, surfaceAlignment;
    int computePreemptionSupported, cooperativeMultiDeviceLaunch;
    struct { char bytes[16]; } uuid;
};
enum cudaDeviceAttr {
    cudaDevAttrMaxThreadsPerBlock = 1, cudaDevAttrMaxBlockDimX = 2, cudaDevAttrMaxBlockDimY = 3,
    cudaDevAttrMaxBlockDimZ = 4, cudaDevAttrMaxGridDimX = 5, cudaDevAttrMaxGridDimY = 6, cudaDevAttrMaxGridDimZ = 7,
    cudaDevAttrMaxSharedMemoryPerBlock = 8, cudaDevAttrTotalConstantMemory = 9, cudaDevAttrWarpSize = 10,
    cudaDevAttrMaxPitch = 11, cudaDevAttrMaxRegistersPerBlock = 12, cudaDevAttrClockRate = 13,
    cudaDevAttrMultiProcessorCount = 16, cudaDevAttrIntegrated = 18, cudaDevAttrCanMapHostMemory = 19,
    cudaDevAttrComputeMode = 20, cudaDevAttrConcurrentKernels = 31, cudaDevAttrMaxThreadsPerMultiProcessor = 39,
    cudaDevAttrAsyncEngineCount = 40, cudaDevAttrUnifiedAddressing = 41, cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76, cudaDevAttrGpuOverlap = 15, cudaDevAttrPageableMemoryAccess = 88, cudaDevAttrManagedMemory = 83, cudaDevAttrCooperativeLaunch = 95, cudaDevAttrConcurrentManagedAccess = 89,
    cudaDevAttrMemoryClockRate = 36, cudaDevAttrGlobalMemoryBusWidth = 37, cudaDevAttrL2CacheSize = 38,
    cudaDevAttrMemoryPoolsSupported = 115, cudaDevAttrKernelExecTimeout = 17,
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

// L2 persistence controls: accepted, no effect (persistingL2CacheMaxSize is 0).
enum cudaAccessProperty { cudaAccessPropertyNormal, cudaAccessPropertyStreaming, cudaAccessPropertyPersisting };
struct cudaAccessPolicyWindow {
    void* base_ptr;
    size_t num_bytes;
    float hitRatio;
    cudaAccessProperty hitProp, missProp;
};
union cudaStreamAttrValue {
    cudaAccessPolicyWindow accessPolicyWindow;
    int syncPolicy;
};
enum cudaStreamAttrID { cudaStreamAttributeAccessPolicyWindow = 1, cudaStreamAttributeSynchronizationPolicy = 3 };
inline cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*) { return cudaSuccess; }
enum cudaLimit { cudaLimitStackSize, cudaLimitPrintfFifoSize, cudaLimitMallocHeapSize,
                 cudaLimitPersistingL2CacheSize = 6 };
inline cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetLimit(size_t* v, cudaLimit l) { *v = l == cudaLimitPrintfFifoSize ? 4u << 20 : 0; return cudaSuccess; }
inline cudaError_t cudaCtxResetPersistingL2Cache() { return cudaSuccess; }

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

template <class T> cudaError_t cudaMemcpyFromSymbol(void* dst, const T& sym, size_t count, size_t offset = 0,
                                                    cudaMemcpyKind = cudaMemcpyDeviceToHost) {
    if (offset + count > sizeof(T)) return cudaErrorInvalidValue;
    memcpy(dst, (const char*)&sym + offset, count);
    return cudaSuccess;
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags);
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithFlags(s, cudaStreamDefault); }
// Metal queues have no priorities: one level, so priority requests are no-ops.
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) {
    if (least) *least = 0;
    if (greatest) *greatest = 0;
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned flags, int) {
    return cudaStreamCreateWithFlags(s, flags);
}
inline cudaError_t cudaStreamGetPriority(cudaStream_t, int* p) { *p = 0; return cudaSuccess; }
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
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned flags);
#define cudaEventInterprocess 0x4
inline cudaError_t cudaEventCreate(cudaEvent_t* e, unsigned flags) { return cudaEventCreateWithFlags(e, flags); }

// ---- IPC: share allocations and events with other processes ----
// Handles are opaque bytes the program passes along itself (shared memory, a pipe).
typedef struct cudaIpcMemHandle_st { char reserved[64]; } cudaIpcMemHandle_t;
typedef struct cudaIpcEventHandle_st { char reserved[64]; } cudaIpcEventHandle_t;
#define cudaIpcMemLazyEnablePeerAccess 0x1
cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr);
cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned flags);
cudaError_t cudaIpcCloseMemHandle(void* devPtr);
cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event);
cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle);
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = 0);
cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaEventQuery(cudaEvent_t e);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventDestroy(cudaEvent_t e);

// ---- 2D copies and pitched memory ----
cudaError_t cudaMallocPitch(void** ptr, size_t* pitch, size_t widthBytes, size_t height);
template <class T> cudaError_t cudaMallocPitch(T** p, size_t* pitch, size_t w, size_t h) {
    return cudaMallocPitch((void**)p, pitch, w, h);
}
cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t widthBytes, size_t height,
                         cudaMemcpyKind kind);
cudaError_t cudaMemset2D(void* ptr, size_t pitch, int value, size_t widthBytes, size_t height);

// ---- CUDA arrays, textures and surfaces (Metal textures underneath) ----
enum cudaChannelFormatKind { cudaChannelFormatKindSigned, cudaChannelFormatKindUnsigned, cudaChannelFormatKindFloat,
                             cudaChannelFormatKindNone };
struct cudaChannelFormatDesc { int x, y, z, w; cudaChannelFormatKind f; };
inline cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, cudaChannelFormatKind f) {
    return {x, y, z, w, f};
}
template <class T> cudaChannelFormatDesc cudaCreateChannelDesc();
#define SILLY_CHANNEL(T, n, kind) \
    template <> inline cudaChannelFormatDesc cudaCreateChannelDesc<T>() { \
        int b = 8 * (int)sizeof(T) / n; \
        return {b, n > 1 ? b : 0, n > 2 ? b : 0, n > 3 ? b : 0, kind}; \
    }
SILLY_CHANNEL(float, 1, cudaChannelFormatKindFloat) SILLY_CHANNEL(int, 1, cudaChannelFormatKindSigned)
SILLY_CHANNEL(unsigned, 1, cudaChannelFormatKindUnsigned) SILLY_CHANNEL(char, 1, cudaChannelFormatKindSigned)
SILLY_CHANNEL(signed char, 1, cudaChannelFormatKindSigned) SILLY_CHANNEL(unsigned char, 1, cudaChannelFormatKindUnsigned)
SILLY_CHANNEL(short, 1, cudaChannelFormatKindSigned) SILLY_CHANNEL(unsigned short, 1, cudaChannelFormatKindUnsigned)
#define SILLY_CHANNELS(T, kind) SILLY_CHANNEL(T##1, 1, kind) SILLY_CHANNEL(T##2, 2, kind) \
    SILLY_CHANNEL(T##3, 3, kind) SILLY_CHANNEL(T##4, 4, kind)
SILLY_CHANNELS(char, cudaChannelFormatKindSigned) SILLY_CHANNELS(uchar, cudaChannelFormatKindUnsigned)
SILLY_CHANNELS(short, cudaChannelFormatKindSigned) SILLY_CHANNELS(ushort, cudaChannelFormatKindUnsigned)
SILLY_CHANNELS(int, cudaChannelFormatKindSigned) SILLY_CHANNELS(uint, cudaChannelFormatKindUnsigned)
SILLY_CHANNELS(float, cudaChannelFormatKindFloat)
#undef SILLY_CHANNELS
#undef SILLY_CHANNEL

typedef struct CUarray_st* cudaArray_t;
typedef struct CUarray_st cudaArray;
typedef const struct CUarray_st* cudaArray_const_t;
#define cudaArrayDefault 0x00
#define cudaArrayLayered 0x01
#define cudaArraySurfaceLoadStore 0x02
#define cudaArrayCubemap 0x04
#define cudaArrayTextureGather 0x08
struct cudaExtent { size_t width, height, depth; };
struct cudaPos { size_t x, y, z; };
struct cudaPitchedPtr { void* ptr; size_t pitch, xsize, ysize; };
inline cudaExtent make_cudaExtent(size_t w, size_t h, size_t d) { return {w, h, d}; }
inline cudaPos make_cudaPos(size_t x, size_t y, size_t z) { return {x, y, z}; }
inline cudaPitchedPtr make_cudaPitchedPtr(void* p, size_t pitch, size_t xs, size_t ys) { return {p, pitch, xs, ys}; }
struct cudaMemcpy3DParms {
    cudaArray_t srcArray;
    cudaPos srcPos;
    cudaPitchedPtr srcPtr;
    cudaArray_t dstArray;
    cudaPos dstPos;
    cudaPitchedPtr dstPtr;
    cudaExtent extent;
    cudaMemcpyKind kind;
};
cudaError_t cudaMallocArray(cudaArray_t* a, const cudaChannelFormatDesc* desc, size_t width, size_t height = 0,
                            unsigned flags = 0);
cudaError_t cudaMalloc3DArray(cudaArray_t* a, const cudaChannelFormatDesc* desc, cudaExtent extent, unsigned flags = 0);
cudaError_t cudaFreeArray(cudaArray_t a);

// Graphics interop (OpenGL only: see cuda_gl_interop.h).
typedef struct cudaGraphicsResource* cudaGraphicsResource_t;
enum cudaGraphicsRegisterFlags {
    cudaGraphicsRegisterFlagsNone = 0,
    cudaGraphicsRegisterFlagsReadOnly = 1,
    cudaGraphicsRegisterFlagsWriteDiscard = 2,
    cudaGraphicsRegisterFlagsSurfaceLoadStore = 4,
    cudaGraphicsRegisterFlagsTextureGather = 8,
};
enum cudaGraphicsMapFlags { cudaGraphicsMapFlagsNone = 0, cudaGraphicsMapFlagsReadOnly = 1, cudaGraphicsMapFlagsWriteDiscard = 2 };
cudaError_t cudaGraphicsMapResources(int count, cudaGraphicsResource_t* r, cudaStream_t s = 0);
cudaError_t cudaGraphicsUnmapResources(int count, cudaGraphicsResource_t* r, cudaStream_t s = 0);
cudaError_t cudaGraphicsResourceGetMappedPointer(void** p, size_t* size, cudaGraphicsResource_t r);
cudaError_t cudaGraphicsSubResourceGetMappedArray(cudaArray_t* a, cudaGraphicsResource_t r, unsigned index, unsigned level);
cudaError_t cudaGraphicsResourceSetMapFlags(cudaGraphicsResource_t r, unsigned flags);
cudaError_t cudaGraphicsUnregisterResource(cudaGraphicsResource_t r);
cudaError_t cudaMemcpyToArray(cudaArray_t dst, size_t wOffsetBytes, size_t hOffset, const void* src, size_t count,
                              cudaMemcpyKind kind);
cudaError_t cudaMemcpyFromArray(void* dst, cudaArray_const_t src, size_t wOffsetBytes, size_t hOffset, size_t count,
                                cudaMemcpyKind kind);
cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOffsetBytes, size_t hOffset, const void* src, size_t spitch,
                                size_t widthBytes, size_t height, cudaMemcpyKind kind);
cudaError_t cudaMemcpy2DFromArray(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffsetBytes, size_t hOffset,
                                  size_t widthBytes, size_t height, cudaMemcpyKind kind);
cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p);

enum cudaResourceType { cudaResourceTypeArray, cudaResourceTypeMipmappedArray, cudaResourceTypeLinear,
                        cudaResourceTypePitch2D };
struct cudaResourceDesc {
    cudaResourceType resType;
    union {
        struct { cudaArray_t array; } array;
        struct { void* mipmap; } mipmap;
        struct { void* devPtr; cudaChannelFormatDesc desc; size_t sizeInBytes; } linear;
        struct { void* devPtr; cudaChannelFormatDesc desc; size_t width, height, pitchInBytes; } pitch2D;
    } res;
};
enum cudaTextureAddressMode { cudaAddressModeWrap, cudaAddressModeClamp, cudaAddressModeMirror, cudaAddressModeBorder };
enum cudaTextureFilterMode { cudaFilterModePoint, cudaFilterModeLinear };
enum cudaTextureReadMode { cudaReadModeElementType, cudaReadModeNormalizedFloat };
enum cudaSurfaceBoundaryMode { cudaBoundaryModeZero, cudaBoundaryModeClamp, cudaBoundaryModeTrap };
struct cudaTextureDesc {
    cudaTextureAddressMode addressMode[3];
    cudaTextureFilterMode filterMode;
    cudaTextureReadMode readMode;
    int sRGB;
    float borderColor[4];
    int normalizedCoords;
    unsigned maxAnisotropy;
    cudaTextureFilterMode mipmapFilterMode;
    float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
    int disableTrilinearOptimization, seamlessCubemap;
};
// Distinct handle types, so a launch can tell them from plain integers.
typedef struct CUtexObject_st* cudaTextureObject_t;
typedef struct CUsurfObject_st* cudaSurfaceObject_t;
cudaError_t cudaCreateTextureObject(cudaTextureObject_t* t, const cudaResourceDesc* res, const cudaTextureDesc* tex,
                                    const void* viewDesc);
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t t);
cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t* s, const cudaResourceDesc* res);
cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t s);

// ---- internals used by code generated by tools/sillycc.py ----
enum silly_kind : unsigned char { silly_value, silly_pointer, silly_texture, silly_surface };
template <class T> constexpr silly_kind silly_kind_of() {
    return std::is_same<T, cudaTextureObject_t>::value ? silly_texture
           : std::is_same<T, cudaSurfaceObject_t>::value ? silly_surface
           : std::is_pointer<T>::value ? silly_pointer : silly_value;
}
struct silly_arg {
    const void* p;
    size_t size;
    silly_kind kind;
    // T is the kernel's declared param type, so args convert like a real CUDA launch.
    template <class T> static silly_arg of(const T& v) { return {&v, sizeof(T), silly_kind_of<T>()}; }
    // A __constant__ symbol, passed by value.
    template <class T> static silly_arg sym(const T& v) { return {&v, sizeof(T), silly_value}; }
};
struct silly_param { size_t size; silly_kind kind; };
struct silly_format { unsigned id; const char* text; };  // device printf/assert formats

struct silly_kernel {
    const char* msl;   // Metal Shading Language source
    const char* name;  // kernel function name
    const unsigned char* lib = nullptr;  // precompiled .metallib (optional, preferred)
    size_t lib_size = 0;
    const silly_format* fmts = nullptr;
    int nfmts = 0;
    const silly_param* params = nullptr;  // for cudaLaunchKernel's void** args
    int nparams = 0;
    const silly_arg* syms = nullptr;  // __constant__ symbols appended after the params
    int nsyms = 0;
    void* pso = nullptr;  // cached MTLComputePipelineState
};

cudaError_t silly_launch(silly_kernel& k, dim3 grid, dim3 block, size_t shared_bytes, cudaStream_t stream,
                         const silly_arg* args, size_t nargs);
inline void silly_launch(silly_kernel& k, dim3 grid, dim3 block, size_t shared_bytes, cudaStream_t stream,
                         std::initializer_list<silly_arg> args) {
    silly_launch(k, grid, block, shared_bytes, stream, args.begin(), args.size());
}

// Each kernel's host stub registers here so (void*)kernel finds its Metal kernel.
bool silly_register(silly_kernel* k, const void* host_fn);

// Launch through a function pointer: `func` is the kernel's name, cast to void*.
cudaError_t cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t shared = 0,
                             cudaStream_t s = 0);
template <class T> cudaError_t cudaLaunchKernel(T* func, dim3 g, dim3 b, void** a, size_t sh = 0, cudaStream_t s = 0) {
    return cudaLaunchKernel((const void*)func, g, b, a, sh, s);
}
// Metal can't promise all blocks run at once, so grid-wide sync is unavailable
// (cudaDevAttrCooperativeLaunch is 0).
inline cudaError_t cudaLaunchCooperativeKernel(const void*, dim3, dim3, void**, size_t = 0, cudaStream_t = 0) {
    return cudaErrorNotSupported;
}
struct cudaFuncAttributes {
    size_t sharedSizeBytes, constSizeBytes, localSizeBytes;
    int maxThreadsPerBlock, numRegs, ptxVersion, binaryVersion, cacheModeCA, maxDynamicSharedSizeBytes;
};
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func);
template <class T> cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, T* f) { return cudaFuncGetAttributes(a, (const void*)f); }
template <class T> cudaError_t cudaOccupancyMaxPotentialBlockSize(int* minGrid, int* block, T* func, size_t = 0, int limit = 0) {
    cudaFuncAttributes a;
    cudaError_t e = cudaFuncGetAttributes(&a, (const void*)func);
    if (e != cudaSuccess) return e;
    *block = limit && limit < a.maxThreadsPerBlock ? limit : a.maxThreadsPerBlock;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    *minGrid = sms * (2048 / *block > 0 ? 2048 / *block : 1);
    return cudaSuccess;
}
template <class T> cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, T* func, int block, size_t = 0) {
    *n = block > 0 ? (2048 / block > 0 ? 2048 / block : 1) : 0;  // ponytail: assumes 2048 threads per core
    return cudaSuccess;
}
