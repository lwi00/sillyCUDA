// sillyCUDA runtime: CUDA runtime calls backed by Metal on Apple Silicon.
//
// Memory is unified, so a device pointer is just MTLBuffer.contents, and plain
// host memory can be wrapped in place for kernels and copies.
//
// Each stream is a Metal command queue. Launches are batched into one open
// command buffer (one compute encoder) and submitted when the GPU is idle,
// every kBatch launches, or at a sync point; that is what keeps launch cost
// low. Stream 0 is CUDA's legacy default stream: it waits for every blocking
// stream and they wait for it, through MTLSharedEvents.
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include "cuda_runtime.h"
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

static const unsigned kBatch = 64;             // max launches per command buffer
static const size_t kBlitMin = 1 << 20;        // sync copies at least this big go through the GPU

struct CUstream_st {
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> open;                 // being filled, not committed
    id<MTLComputeCommandEncoder> compute;      // open compute encoder on `open`
    id<MTLComputePipelineState> boundPso;      // pipeline bound on `compute`
    id<MTLCommandBuffer> last;                 // last committed
    id<MTLSharedEvent> done;                   // reaches `signaled` when `last` completes
    uint64_t signaled = 0;
    id<MTLSharedEvent> hostDone;               // signaled by the CPU after each host callback
    uint64_t hostCalls = 0;
    std::map<CUstream_st*, uint64_t> waited;   // other streams' values already waited on
    unsigned batched = 0;
    bool blocking = true;
};

struct CUevent_st {
    id<MTLSharedEvent> ev;                     // stream's event and value at record time
    uint64_t value = 0;
    id<MTLCommandBuffer> cb;
    std::atomic<double> ms{0};                 // host time the recorded work completed
    std::atomic<unsigned> gen{0};
};

// ponytail: one global lock around the whole API; GPU waits happen outside it.
// Per-stream locks if many host threads launch concurrently.
static std::recursive_mutex mu;
#define LOCK std::lock_guard<std::recursive_mutex> lock_(mu)

static id<MTLDevice> dev;
static CUstream_st* legacy;                    // stream 0
static std::vector<CUstream_st*> streams;      // live streams, legacy first
static std::map<uintptr_t, id<MTLBuffer>> buffers;  // cudaMalloc base -> buffer
static cudaError_t lastError = cudaSuccess;
static std::atomic<int> asyncError{cudaSuccess};    // set by command buffer completion

static double hostMs() {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}

static cudaError_t fail(cudaError_t e) {
    lastError = e;
    return e;
}

static CUstream_st* newStream(bool blocking) {
    CUstream_st* s = new CUstream_st;
    s->queue = [dev newCommandQueue];
    s->done = [dev newSharedEvent];
    s->hostDone = [dev newSharedEvent];
    s->blocking = blocking;
    streams.push_back(s);
    return s;
}

static bool init() {
    if (!dev) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev) legacy = newStream(true);
    }
    return dev != nil;
}

static CUstream_st* S(cudaStream_t s) { return s ? s : legacy; }

static bool syncs(CUstream_st* a, CUstream_st* b) {
    return a != b && ((a == legacy && b->blocking) || (b == legacy && a->blocking));
}

static void endCompute(CUstream_st* s) {
    if (!s->compute) return;
    [s->compute endEncoding];
    s->compute = nil;
    s->boundPso = nil;
}

static void ensureOpen(CUstream_st* s) {
    if (!s->open) s->open = [s->queue commandBuffer];
}

static void submit(CUstream_st* s);

static void onComplete(CUstream_st* s, id<MTLCommandBuffer> c) {
    if (c.error) {
        fprintf(stderr, "sillyCUDA: GPU work failed: %s\n", c.error.localizedDescription.UTF8String);
        asyncError.store(cudaErrorLaunchFailure);
    }
    // GPU went idle with launches still batched: send them now. try_lock, because
    // a thread holding the lock may itself be about to submit.
    if (mu.try_lock()) {
        if (s->open && s->last == c) submit(s);
        mu.unlock();
    }
}

static void submit(CUstream_st* s) {
    if (!s->open) return;
    endCompute(s);
    id<MTLCommandBuffer> cb = s->open;
    [cb encodeSignalEvent:s->done value:++s->signaled];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { onComplete(s, c); }];
    [cb commit];
    s->last = cb;
    s->open = nil;
    s->batched = 0;
}

// Before enqueueing on s: order it after the streams the legacy rules tie it to.
static void begin(CUstream_st* s) {
    for (CUstream_st* t : streams) {
        if (!syncs(s, t)) continue;
        submit(t);
        if (t->signaled > s->waited[t]) {
            ensureOpen(s);
            endCompute(s);
            [s->open encodeWaitForEvent:t->done value:t->signaled];
            s->waited[t] = t->signaled;
        }
    }
}

// The GPU writes the shared event's value directly: cheaper and fresher than
// asking the command buffer for its status.
static bool busy(CUstream_st* s) { return s->open || s->done.signaledValue < s->signaled; }

// Nothing in flight that work on s would have to wait for.
static bool idle(CUstream_st* s) {
    if (busy(s)) return false;
    for (CUstream_st* t : streams)
        if (syncs(s, t) && busy(t)) return false;
    return true;
}

static void maybeSubmit(CUstream_st* s) {
    if (++s->batched >= kBatch || s->done.signaledValue >= s->signaled) submit(s);
}

struct Wait {
    id<MTLSharedEvent> ev;
    uint64_t value = 0;
    id<MTLCommandBuffer> cb;
};

// Spin on the event briefly (GPU round trips are ~100 µs; a blocking wait adds
// ~80 µs of wake-up latency), then block so long kernels don't burn a core.
static void waitFor(const Wait& w) {
    if (!w.cb) return;
    double deadline = hostMs() + 2.0;
    for (unsigned i = 0; w.ev.signaledValue < w.value; i++)
        if ((i & 255) == 0 && hostMs() > deadline) {
            [w.cb waitUntilCompleted];
            return;
        }
}

// Order s after its dependencies, submit, and return what to wait on.
static Wait flush(CUstream_st* s) {
    begin(s);
    submit(s);
    return {s->done, s->signaled, s->last};
}

static cudaError_t collectAsyncError() {
    int e = asyncError.exchange(cudaSuccess);
    if (e != cudaSuccess) lastError = (cudaError_t)e;
    return lastError;
}

// ---- memory ----

static id<MTLBuffer> findBuffer(const void* ptr, NSUInteger* offset) {
    uintptr_t a = (uintptr_t)ptr;
    auto it = buffers.upper_bound(a);
    if (it == buffers.begin()) return nil;
    --it;
    if (a >= it->first + it->second.length) return nil;
    *offset = a - it->first;
    return it->second;
}

// Plain host memory (malloc, stack, globals) is wrapped in place, no copy.
// Metal needs page-aligned memory, so we wrap the whole VM map entry holding
// the pointer, and reuse one wrapper per entry: Metal orders work by buffer
// *object*, so two wrappers of the same memory would race each other.
struct HostWrap {
    id<MTLBuffer> buf;
    uintptr_t start, size;
    unsigned object;  // VM object id: changes if the memory is unmapped and remapped
};
static std::map<uintptr_t, HostWrap> hostWraps;  // by start

// All streams finish what they have queued before anything new starts. Needed
// when a new wrapper overlaps an old one that queued work may still use.
static void globalBarrier() {
    for (CUstream_st* s : streams) submit(s);
    for (CUstream_st* s : streams) {
        ensureOpen(s);
        for (CUstream_st* t : streams) {
            if (!t->signaled) continue;
            [s->open encodeWaitForEvent:t->done value:t->signaled];
            if (t != s) s->waited[t] = t->signaled;
        }
    }
}

static id<MTLBuffer> wrapHost(const void* ptr, NSUInteger* offset) {
    mach_vm_address_t addr = (mach_vm_address_t)ptr;
    mach_vm_size_t size = 0;
    natural_t depth = 0;
    vm_region_submap_info_data_64_t info;
    for (;;) {
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &addr, &size, &depth, (vm_region_recurse_info_t)&info, &count) !=
            KERN_SUCCESS)
            return nil;
        if (!info.is_submap) break;
        depth++;
    }
    if (addr > (mach_vm_address_t)ptr) return nil;  // not mapped
    size = std::min<mach_vm_size_t>(size, dev.maxBufferLength & ~(mach_vm_size_t)(vm_page_size - 1));
    uintptr_t start = (uintptr_t)addr, p = (uintptr_t)ptr;
    if (p >= start + size) return nil;

    auto it = hostWraps.find(start);
    if (it != hostWraps.end() && it->second.size == size && it->second.object == info.object_id) {
        *offset = p - start;
        return it->second.buf;
    }
    // New or changed entry: drop wrappers it overlaps, ordering any work that used them.
    bool overlapped = false;
    for (auto w = hostWraps.begin(); w != hostWraps.end();) {
        if (w->second.start < start + size && start < w->second.start + w->second.size) {
            overlapped = true;
            w = hostWraps.erase(w);
        } else {
            ++w;
        }
    }
    if (overlapped) globalBarrier();
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void*)start length:size options:MTLResourceStorageModeShared
                                       deallocator:nil];
    if (!b) return nil;
    hostWraps[start] = {b, start, (uintptr_t)size, info.object_id};
    *offset = p - start;
    return b;
}

static id<MTLBuffer> resolve(const void* ptr, NSUInteger* offset) {
    id<MTLBuffer> b = findBuffer(ptr, offset);
    return b ? b : wrapHost(ptr, offset);
}

cudaError_t cudaMalloc(void** ptr, size_t size) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    id<MTLBuffer> b = [dev newBufferWithLength:(size ? size : 1) options:MTLResourceStorageModeShared];
    if (!b) return fail(cudaErrorMemoryAllocation);
    *ptr = b.contents;
    buffers[(uintptr_t)*ptr] = b;
    return cudaSuccess;
}

// No sync needed: command buffers keep the buffers they use alive.
cudaError_t cudaFree(void* ptr) {
    LOCK;
    if (!ptr) return cudaSuccess;
    return buffers.erase((uintptr_t)ptr) ? cudaSuccess : fail(cudaErrorInvalidValue);
}

static cudaError_t copy(void* dst, const void* src, size_t n, cudaStream_t st, bool sync) {
    if (!n) return cudaSuccess;
    Wait wait;
    bool cpu = true;
    {
        LOCK;
        if (!init()) return fail(cudaErrorNoDevice);
        CUstream_st* s = S(st);
        if (sync && n < kBlitMin && idle(s)) {  // fast path: nothing to wait for
            memcpy(dst, src, n);
            return cudaSuccess;
        }
        NSUInteger od = 0, os = 0;
        id<MTLBuffer> bd = nil, bs = nil;
        if ((!sync || n >= kBlitMin) && ((uintptr_t)dst | (uintptr_t)src | n) % 4 == 0) {
            bd = resolve(dst, &od);
            bs = resolve(src, &os);
        }
        if (bd && bs) {
            begin(s);
            ensureOpen(s);
            endCompute(s);
            id<MTLBlitCommandEncoder> blit = [s->open blitCommandEncoder];
            [blit copyFromBuffer:bs sourceOffset:os toBuffer:bd destinationOffset:od size:n];
            [blit endEncoding];
            cpu = false;
            if (sync) wait = flush(s);
            else maybeSubmit(s);
        } else {
            wait = flush(s);  // ponytail: an unwrappable async copy degrades to sync
        }
    }
    waitFor(wait);
    if (cpu) memcpy(dst, src, n);
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) { return copy(dst, src, n, 0, true); }
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t s) {
    return copy(dst, src, n, s, false);
}

static cudaError_t fill(void* ptr, int value, size_t n, cudaStream_t st, bool sync) {
    if (!n) return cudaSuccess;
    Wait wait;
    bool cpu = true;
    {
        LOCK;
        if (!init()) return fail(cudaErrorNoDevice);
        CUstream_st* s = S(st);
        if (sync && idle(s)) {
            memset(ptr, value, n);
            return cudaSuccess;
        }
        NSUInteger off = 0;
        id<MTLBuffer> b = ((uintptr_t)ptr | n) % 4 == 0 ? resolve(ptr, &off) : nil;
        if (b) {
            begin(s);
            ensureOpen(s);
            endCompute(s);
            id<MTLBlitCommandEncoder> blit = [s->open blitCommandEncoder];
            [blit fillBuffer:b range:NSMakeRange(off, n) value:(uint8_t)value];
            [blit endEncoding];
            cpu = false;
            if (sync) wait = flush(s);
            else maybeSubmit(s);
        } else {
            wait = flush(s);
        }
    }
    waitFor(wait);
    if (cpu) memset(ptr, value, n);
    return cudaSuccess;
}

cudaError_t cudaMemset(void* ptr, int value, size_t n) { return fill(ptr, value, n, 0, true); }
cudaError_t cudaMemsetAsync(void* ptr, int value, size_t n, cudaStream_t s) { return fill(ptr, value, n, s, false); }

// ---- synchronization ----

cudaError_t cudaDeviceSynchronize() {
    std::vector<Wait> wait;
    {
        LOCK;
        if (!init()) return fail(cudaErrorNoDevice);
        for (CUstream_st* s : streams) {
            submit(s);
            wait.push_back({s->done, s->signaled, s->last});
        }
    }
    for (const Wait& w : wait) waitFor(w);
    LOCK;
    return collectAsyncError();
}

// ponytail: keeps streams alive (handlers may still reference them).
cudaError_t cudaDeviceReset() {
    cudaDeviceSynchronize();
    LOCK;
    buffers.clear();
    hostWraps.clear();
    lastError = cudaSuccess;
    asyncError.store(cudaSuccess);
    return cudaSuccess;
}

cudaError_t cudaGetLastError() {
    LOCK;
    collectAsyncError();
    cudaError_t e = lastError;
    lastError = cudaSuccess;
    return e;
}

cudaError_t cudaPeekAtLastError() {
    LOCK;
    return lastError != cudaSuccess ? lastError : (cudaError_t)asyncError.load();
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    *s = newStream(!(flags & cudaStreamNonBlocking));
    return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t st) {
    Wait wait;
    {
        LOCK;
        if (!init()) return fail(cudaErrorNoDevice);
        wait = flush(S(st));
    }
    waitFor(wait);
    LOCK;
    return collectAsyncError();
}

cudaError_t cudaStreamQuery(cudaStream_t st) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    CUstream_st* s = S(st);
    submit(s);  // a query must never leave work parked in a batch
    return busy(s) ? cudaErrorNotReady : cudaSuccess;
}

cudaError_t cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t e, unsigned) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    if (!e) return fail(cudaErrorInvalidResourceHandle);
    if (!e->ev) return cudaSuccess;  // never recorded: nothing to wait for
    CUstream_st* s = S(st);
    ensureOpen(s);
    endCompute(s);
    [s->open encodeWaitForEvent:e->ev value:e->value];
    return cudaSuccess;
}

// The queue finishes the stream's work on its own; the struct is kept because
// completion handlers may still point at it. ponytail: small leak per stream.
cudaError_t cudaStreamDestroy(cudaStream_t st) {
    LOCK;
    if (!st || st == legacy) return fail(cudaErrorInvalidResourceHandle);
    submit(st);
    streams.erase(std::remove(streams.begin(), streams.end(), st), streams.end());
    for (CUstream_st* s : streams) s->waited.erase(st);
    return cudaSuccess;
}

// The callback runs once the stream's earlier work completes; the stream's later
// work waits on the CPU-signaled event, so it starts only after the callback returns.
static cudaError_t enqueueHost(cudaStream_t st, void (^fn)(void)) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    CUstream_st* s = S(st);
    begin(s);
    ensureOpen(s);
    uint64_t v = ++s->hostCalls;
    id<MTLSharedEvent> hostDone = s->hostDone;
    [s->open addCompletedHandler:^(id<MTLCommandBuffer>) {
        fn();
        hostDone.signaledValue = v;
    }];
    submit(s);
    ensureOpen(s);
    [s->open encodeWaitForEvent:hostDone value:v];
    return cudaSuccess;
}

cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void* userData) {
    if (!fn) return cudaErrorInvalidValue;
    return enqueueHost(s, ^{ fn(userData); });
}

cudaError_t cudaStreamAddCallback(cudaStream_t s, cudaStreamCallback_t cb, void* userData, unsigned) {
    if (!cb) return cudaErrorInvalidValue;
    return enqueueHost(s, ^{ cb(s, cudaSuccess, userData); });
}

// ---- events ----

cudaError_t cudaEventCreate(cudaEvent_t* e) {
    *e = new CUevent_st;
    return cudaSuccess;
}

// Records a marker: the event completes when all prior work on the stream does.
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t st) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    if (!e) return fail(cudaErrorInvalidResourceHandle);
    CUstream_st* s = S(st);
    begin(s);
    ensureOpen(s);  // even an empty buffer completes in order, which is all a marker needs
    unsigned gen = ++e->gen;
    e->ms.store(0);
    [s->open addCompletedHandler:^(id<MTLCommandBuffer>) {
        if (e->gen.load() == gen) e->ms.store(hostMs());
    }];
    submit(s);
    e->ev = s->done;
    e->value = s->signaled;
    e->cb = s->last;
    return cudaSuccess;
}

static bool eventDone(cudaEvent_t e) { return !e->ev || e->ev.signaledValue >= e->value; }

cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    Wait w;
    {
        LOCK;
        if (!e) return fail(cudaErrorInvalidResourceHandle);
        w = {e->ev, e->value, e->cb};
    }
    waitFor(w);
    while (w.cb && e->ms.load() == 0) {}  // completion handler stamps the time right after
    return cudaSuccess;
}

cudaError_t cudaEventQuery(cudaEvent_t e) {
    LOCK;
    if (!e) return fail(cudaErrorInvalidResourceHandle);
    return eventDone(e) ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    LOCK;
    if (!start || !end || !start->cb || !end->cb) return fail(cudaErrorInvalidResourceHandle);
    if (!eventDone(start) || !eventDone(end)) return cudaErrorNotReady;
    // Done on the GPU; the completion handler stamps the time a moment later.
    while (!start->ms.load() || !end->ms.load()) {}
    *ms = (float)(end->ms.load() - start->ms.load());
    return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t e) {
    if (!e) return cudaErrorInvalidResourceHandle;
    cudaEventSynchronize(e);  // its completion handler still points at it
    delete e;
    return cudaSuccess;
}

// ---- device ----

const char* cudaGetErrorName(cudaError_t e) {
    switch (e) {
#define NAME(x) case x: return #x;
        NAME(cudaSuccess) NAME(cudaErrorInvalidValue) NAME(cudaErrorMemoryAllocation)
        NAME(cudaErrorInvalidConfiguration) NAME(cudaErrorNoDevice) NAME(cudaErrorInvalidDevice)
        NAME(cudaErrorInvalidKernelImage) NAME(cudaErrorInvalidResourceHandle) NAME(cudaErrorNotReady)
        NAME(cudaErrorLaunchFailure)
#undef NAME
    }
    return "cudaErrorUnknown";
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
        case cudaErrorInvalidResourceHandle: return "invalid resource handle";
        case cudaErrorNotReady: return "device not ready";
        case cudaErrorLaunchFailure: return "unspecified launch failure";
    }
    return "unknown error";
}

cudaError_t cudaGetDeviceCount(int* count) {
    LOCK;
    *count = init() ? 1 : 0;
    return *count ? cudaSuccess : fail(cudaErrorNoDevice);
}

cudaError_t cudaGetDevice(int* device) {
    *device = 0;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
    LOCK;
    return device == 0 ? cudaSuccess : fail(cudaErrorInvalidDevice);
}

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
    LOCK;
    if (device != 0 || !init()) return fail(cudaErrorInvalidDevice);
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
    p->sharedMemPerMultiprocessor = dev.maxThreadgroupMemoryLength;
    p->regsPerMultiprocessor = 65536;
    p->memoryClockRate = 0;
    p->memoryBusWidth = 0;
    p->l2CacheSize = 0;
    p->computeMode = cudaComputeModeDefault;
    p->asyncEngineCount = 1;
    p->integrated = p->canMapHostMemory = p->unifiedAddressing = p->managedMemory = p->concurrentKernels = 1;
    // CPU and GPU atomics on the same memory lose updates while a kernel runs
    // (measured: systemWideAtomics sample), so CPU access must wait for a sync.
    p->concurrentManagedAccess = 0;
    p->pageableMemoryAccess = p->deviceOverlap = 1;
    return cudaSuccess;
}

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, device);
    if (e != cudaSuccess) return e;
    switch (attr) {
        case cudaDevAttrMaxThreadsPerBlock: *value = p.maxThreadsPerBlock; break;
        case cudaDevAttrMaxBlockDimX: *value = p.maxThreadsDim[0]; break;
        case cudaDevAttrMaxBlockDimY: *value = p.maxThreadsDim[1]; break;
        case cudaDevAttrMaxBlockDimZ: *value = p.maxThreadsDim[2]; break;
        case cudaDevAttrMaxGridDimX: *value = p.maxGridSize[0]; break;
        case cudaDevAttrMaxGridDimY: *value = p.maxGridSize[1]; break;
        case cudaDevAttrMaxGridDimZ: *value = p.maxGridSize[2]; break;
        case cudaDevAttrMaxSharedMemoryPerBlock: *value = (int)p.sharedMemPerBlock; break;
        case cudaDevAttrTotalConstantMemory: *value = (int)p.totalConstMem; break;
        case cudaDevAttrWarpSize: *value = p.warpSize; break;
        case cudaDevAttrMaxPitch: *value = INT32_MAX; break;
        case cudaDevAttrMaxRegistersPerBlock: *value = p.regsPerBlock; break;
        case cudaDevAttrClockRate: *value = p.clockRate; break;
        case cudaDevAttrMultiProcessorCount: *value = p.multiProcessorCount; break;
        case cudaDevAttrIntegrated: *value = p.integrated; break;
        case cudaDevAttrCanMapHostMemory: *value = p.canMapHostMemory; break;
        case cudaDevAttrComputeMode: *value = p.computeMode; break;
        case cudaDevAttrConcurrentKernels: *value = p.concurrentKernels; break;
        case cudaDevAttrMaxThreadsPerMultiProcessor: *value = p.maxThreadsPerMultiProcessor; break;
        case cudaDevAttrAsyncEngineCount: *value = p.asyncEngineCount; break;
        case cudaDevAttrUnifiedAddressing: *value = p.unifiedAddressing; break;
        case cudaDevAttrComputeCapabilityMajor: *value = p.major; break;
        case cudaDevAttrComputeCapabilityMinor: *value = p.minor; break;
        case cudaDevAttrManagedMemory: *value = p.managedMemory; break;
        case cudaDevAttrGpuOverlap: *value = p.deviceOverlap; break;
        case cudaDevAttrPageableMemoryAccess: *value = p.pageableMemoryAccess; break;
        case cudaDevAttrConcurrentManagedAccess: *value = p.concurrentManagedAccess; break;
        default: return fail(cudaErrorInvalidValue);
    }
    return cudaSuccess;
}

cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) {
    *can = 0;  // a single GPU has no peers
    return cudaSuccess;
}

cudaError_t cudaMemGetInfo(size_t* freeBytes, size_t* total) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    *total = dev.recommendedMaxWorkingSetSize;
    size_t used = dev.currentAllocatedSize;
    *freeBytes = used < *total ? *total - used : 0;
    return cudaSuccess;
}

// ---- kernel launch ----

static id<MTLComputePipelineState> pipeline(silly_kernel& k) {
    if (k.pso) return (__bridge id<MTLComputePipelineState>)k.pso;
    NSError* err = nil;
    id<MTLLibrary> lib = nil;
    if (k.lib) {  // precompiled at build time: skips the MSL front end
        dispatch_data_t d = dispatch_data_create(k.lib, k.lib_size, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        lib = [dev newLibraryWithData:d error:&err];
    }
    if (!lib && k.msl) lib = [dev newLibraryWithSource:@(k.msl) options:nil error:&err];
    id<MTLFunction> fn = [lib newFunctionWithName:@(k.name)];
    id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pso) {
        fprintf(stderr, "sillyCUDA: cannot build kernel '%s': %s\n", k.name,
                err ? err.localizedDescription.UTF8String : "function not found");
        return nil;
    }
    k.pso = (__bridge_retained void*)pso;
    return pso;
}

void silly_launch(silly_kernel& k, dim3 grid, dim3 block, size_t shared_bytes, cudaStream_t stream,
                  std::initializer_list<silly_arg> args) {
    LOCK;
    if (!init()) {
        fail(cudaErrorNoDevice);
        return;
    }
    id<MTLComputePipelineState> pso = pipeline(k);
    if (!pso) {
        fail(cudaErrorInvalidKernelImage);
        return;
    }
    NSUInteger threads = (NSUInteger)block.x * block.y * block.z;
    NSUInteger shared = (shared_bytes + 15) & ~(NSUInteger)15;  // Metal wants multiples of 16
    if (!threads || !grid.x || !grid.y || !grid.z || threads > pso.maxTotalThreadsPerThreadgroup ||
        pso.staticThreadgroupMemoryLength + shared > dev.maxThreadgroupMemoryLength) {
        fprintf(stderr, "sillyCUDA: bad launch config for '%s' (%lu threads/block, %lu shared bytes)\n", k.name,
                (unsigned long)threads, (unsigned long)(pso.staticThreadgroupMemoryLength + shared));
        fail(cudaErrorInvalidConfiguration);
        return;
    }

    // Resolve pointers before touching the encoder, so a bad arg leaves no half-encoded launch.
    id<MTLBuffer> bufs[32];
    NSUInteger offs[32];
    if (args.size() > 32) {
        fail(cudaErrorInvalidValue);
        return;
    }
    NSUInteger i = 0;
    for (const silly_arg& a : args) {
        bufs[i] = nil;
        offs[i] = 0;
        if (a.is_ptr) {
            const void* ptr = *(const void* const*)a.p;
            if (ptr && !(bufs[i] = resolve(ptr, &offs[i]))) {
                fprintf(stderr, "sillyCUDA: kernel '%s' arg %lu is not a valid pointer\n", k.name, (unsigned long)i);
                fail(cudaErrorInvalidValue);
                return;
            }
        }
        ++i;
    }

    CUstream_st* s = S(stream);
    begin(s);
    ensureOpen(s);
    if (!s->compute) s->compute = [s->open computeCommandEncoder];  // serial: dispatches run in order
    id<MTLComputeCommandEncoder> enc = s->compute;
    if (s->boundPso != pso) {
        [enc setComputePipelineState:pso];
        s->boundPso = pso;
    }
    [enc setThreadgroupMemoryLength:shared atIndex:0];
    i = 0;
    for (const silly_arg& a : args) {
        if (a.is_ptr) {
            [enc setBuffer:bufs[i] offset:offs[i] atIndex:i];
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
    maybeSubmit(s);
}
