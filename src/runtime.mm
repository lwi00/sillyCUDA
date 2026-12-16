// sillyCUDA runtime: CUDA runtime calls backed by Metal on Apple Silicon.
// Unified memory means a device pointer is just MTLBuffer.contents.
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include "cuda_runtime.h"
#include <cstdio>
#include <cstring>
#include <map>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLCommandBuffer> pending;  // last committed, not yet waited on
static std::map<uintptr_t, id<MTLBuffer>> buffers;  // base address -> buffer
static cudaError_t lastError = cudaSuccess;

static void init() {
    if (dev) return;
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
}

static cudaError_t fail(cudaError_t e) {
    lastError = e;
    return e;
}

// Find the buffer that contains ptr (ptr may point inside an allocation).
static id<MTLBuffer> findBuffer(const void* ptr, NSUInteger* offset) {
    uintptr_t a = (uintptr_t)ptr;
    auto it = buffers.upper_bound(a);
    if (it == buffers.begin()) return nil;
    --it;
    if (a >= it->first + it->second.length) return nil;
    *offset = a - it->first;
    return it->second;
}

cudaError_t cudaMalloc(void** ptr, size_t size) {
    init();
    id<MTLBuffer> b = [dev newBufferWithLength:(size ? size : 1) options:MTLResourceStorageModeShared];
    if (!b) return fail(cudaErrorMemoryAllocation);
    *ptr = b.contents;
    buffers[(uintptr_t)*ptr] = b;
    return cudaSuccess;
}

cudaError_t cudaFree(void* ptr) {
    if (!ptr) return cudaSuccess;
    cudaDeviceSynchronize();
    return buffers.erase((uintptr_t)ptr) ? cudaSuccess : fail(cudaErrorInvalidValue);
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind) {
    cudaDeviceSynchronize();
    memcpy(dst, src, count);
    return cudaSuccess;
}

cudaError_t cudaMemset(void* ptr, int value, size_t count) {
    cudaDeviceSynchronize();
    memset(ptr, value, count);
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() {
    if (pending) {
        [pending waitUntilCompleted];
        if (pending.error) {
            fprintf(stderr, "sillyCUDA: kernel failed: %s\n", pending.error.localizedDescription.UTF8String);
            fail(cudaErrorLaunchFailure);
        }
        pending = nil;
    }
    return lastError;
}

cudaError_t cudaGetLastError() {
    cudaError_t e = lastError;
    lastError = cudaSuccess;
    return e;
}

cudaError_t cudaPeekAtLastError() { return lastError; }

// ponytail: keeps allocations alive (real reset frees them); fine for programs
// that reset only on exit.
cudaError_t cudaDeviceReset() {
    cudaDeviceSynchronize();
    lastError = cudaSuccess;
    return cudaSuccess;
}

cudaError_t cudaGetDeviceCount(int* count) {
    init();
    *count = dev ? 1 : 0;
    return dev ? cudaSuccess : fail(cudaErrorNoDevice);
}

cudaError_t cudaGetDevice(int* device) {
    *device = 0;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) { return device == 0 ? cudaSuccess : fail(cudaErrorInvalidDevice); }

// Metal doesn't expose the GPU core count; the IO registry does.
static int gpuCoreCount() {
    int cores = 0;
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) != KERN_SUCCESS)
        return 8;
    io_object_t s;
    while (!cores && (s = IOIteratorNext(it))) {
        CFTypeRef v = IORegistryEntrySearchCFProperty(s, kIOServicePlane, CFSTR("gpu-core-count"), kCFAllocatorDefault,
                                                      kIORegistryIterateRecursively);
        if (v) {
            CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &cores);
            CFRelease(v);
        }
        IOObjectRelease(s);
    }
    IOObjectRelease(it);
    return cores ? cores : 8;
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int device) {
    init();
    if (device != 0 || !dev) return fail(cudaErrorInvalidDevice);
    *p = cudaDeviceProp{};
    snprintf(p->name, sizeof p->name, "%s", dev.name.UTF8String);
    p->totalGlobalMem = dev.recommendedMaxWorkingSetSize;
    p->sharedMemPerBlock = dev.maxThreadgroupMemoryLength;
    p->totalConstMem = 64 * 1024;
    p->memPitch = SIZE_MAX;
    p->regsPerBlock = 65536;
    p->warpSize = 32;
    MTLSize t = dev.maxThreadsPerThreadgroup;
    p->maxThreadsPerBlock = 1024;
    p->maxThreadsDim[0] = (int)t.width; p->maxThreadsDim[1] = (int)t.height; p->maxThreadsDim[2] = (int)t.depth;
    p->maxGridSize[0] = INT32_MAX; p->maxGridSize[1] = 65535; p->maxGridSize[2] = 65535;
    p->clockRate = 1400000;  // kHz; not exposed by Metal
    p->major = 8;            // advertise sm_80-class features (we support what sillycc translates)
    p->minor = 0;
    p->multiProcessorCount = gpuCoreCount();
    p->maxThreadsPerMultiProcessor = 1024;
    p->integrated = p->canMapHostMemory = p->unifiedAddressing = p->managedMemory = p->concurrentKernels = 1;
    return cudaSuccess;
}

// ponytail: recording an event drains the queue, so timings are exact but
// recording serializes work. Use MTLSharedEvent timestamps if that hurts.
struct CUevent_st { double ms; };

cudaError_t cudaEventCreate(cudaEvent_t* e) {
    *e = new CUevent_st{0};
    return cudaSuccess;
}

cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) {
    cudaDeviceSynchronize();
    e->ms = [NSProcessInfo processInfo].systemUptime * 1000.0;
    return cudaSuccess;
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    *ms = (float)(end->ms - start->ms);
    return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t e) {
    delete e;
    return cudaSuccess;
}

const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorInvalidConfiguration: return "invalid configuration argument";
        case cudaErrorNoDevice: return "no CUDA-capable device is detected";
        case cudaErrorInvalidDevice: return "invalid device ordinal";
        case cudaErrorInvalidKernelImage: return "device kernel image is invalid";
        case cudaErrorLaunchFailure: return "unspecified launch failure";
    }
    return "unknown error";
}

void silly_launch(silly_kernel& k, dim3 grid, dim3 block, size_t shared_bytes, std::initializer_list<silly_arg> args) {
    init();
    if (!k.pso) {
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(k.msl) options:nil error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@(k.name)];
        id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!pso) {
            fprintf(stderr, "sillyCUDA: cannot build kernel '%s': %s\n", k.name,
                    err ? err.localizedDescription.UTF8String : "function not found");
            fail(cudaErrorInvalidKernelImage);
            return;
        }
        k.pso = (__bridge_retained void*)pso;
    }
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)k.pso;
    NSUInteger threads = (NSUInteger)block.x * block.y * block.z;
    NSUInteger shared = (shared_bytes + 15) & ~(NSUInteger)15;  // Metal wants multiples of 16
    if (!threads || !grid.x || !grid.y || !grid.z || threads > pso.maxTotalThreadsPerThreadgroup ||
        pso.staticThreadgroupMemoryLength + shared > dev.maxThreadgroupMemoryLength) {
        fprintf(stderr, "sillyCUDA: bad launch config for '%s' (%lu threads/block, %lu shared bytes)\n", k.name,
                (unsigned long)threads, (unsigned long)(pso.staticThreadgroupMemoryLength + shared));
        fail(cudaErrorInvalidConfiguration);
        return;
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    if (shared) [enc setThreadgroupMemoryLength:shared atIndex:0];
    NSUInteger i = 0;
    for (const silly_arg& a : args) {
        if (a.is_ptr) {
            const void* ptr = *(const void* const*)a.p;
            NSUInteger off = 0;
            id<MTLBuffer> b = findBuffer(ptr, &off);
            if (!b && ptr) {
                fprintf(stderr, "sillyCUDA: kernel '%s' arg %lu is not a cudaMalloc pointer\n", k.name, (unsigned long)i);
                [enc endEncoding];
                fail(cudaErrorInvalidValue);
                return;
            }
            [enc setBuffer:b offset:off atIndex:i];
        } else if (a.size <= 4096) {
            [enc setBytes:a.p length:a.size atIndex:i];
        } else {  // setBytes caps at 4 KB; big __constant__ arrays get a snapshot buffer
            [enc setBuffer:[dev newBufferWithBytes:a.p length:a.size options:MTLResourceStorageModeShared]
                    offset:0 atIndex:i];
        }
        ++i;
    }
    [enc dispatchThreadgroups:MTLSizeMake(grid.x, grid.y, grid.z)
        threadsPerThreadgroup:MTLSizeMake(block.x, block.y, block.z)];
    [enc endEncoding];
    [cb commit];
    pending = cb;  // same queue => in-order with earlier launches
}
