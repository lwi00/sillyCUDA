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
#include <malloc/malloc.h>
#import <IOKit/IOKitLib.h>
#include "cuda_runtime.h"
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <string>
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

// An interprocess event's state, in shared memory every process using it maps.
// Records anywhere bump `recorded`; their completion raises `completed` to their number.
struct IpcEventPage {
    std::atomic<uint64_t> recorded, completed;
};

// Waits on interprocess events poll the shared page: the record may be in another process.
// ponytail: 20 µs polling; a cross-process wakeup (kqueue on a pipe) if it ever matters.
static void ipcWait(IpcEventPage* page, uint64_t target) {
    while (page->completed.load() < target) usleep(20);
}

struct CUevent_st {
    IpcEventPage* ipc = nullptr;               // set for cudaEventInterprocess events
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
static cudaError_t stickyError = cudaSuccess;      // from GPU work: every sync reports it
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

// Device printf/assert buffer, bound to every kernel at index 30 (see
// tools/silly_device.metal): [0] assert flag, [1] words used, [2...] records.
static const uint32_t kPrintfWords = 1u << 20;
static id<MTLBuffer> statusBuf;
static std::map<unsigned, const char*> formats;  // format id -> text

static bool init() {
    if (!dev) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        legacy = newStream(true);
        statusBuf = [dev newBufferWithLength:(2 + kPrintfWords) * 4 options:MTLResourceStorageModeShared];
        memset(statusBuf.contents, 0, 8);
        atexit([] { cudaDeviceSynchronize(); });  // like CUDA's teardown: print pending device output
    }
    return true;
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

// One printf conversion with the value a kernel recorded ({tag, lo, hi}, see silly_device.metal).
static std::string formatOne(std::string spec, char conv, const uint32_t* v) {
    spec.erase(std::remove_if(spec.begin(), spec.end(), [](char c) { return strchr("hlLqjzt", c); }), spec.end());
    spec.pop_back();  // conversion char; re-added with our own length modifier
    uint64_t bits = v[1] | (uint64_t)v[2] << 32;
    bool isFloat = v[0] == 5;
    float f;
    memcpy(&f, &v[1], 4);
    int64_t sv = v[0] == 1 ? (int32_t)v[1] : v[0] == 2 ? (int64_t)v[1] : isFloat ? (int64_t)f : (int64_t)bits;
    char buf[512];
    if (strchr("diuoxXc", conv)) {
        if (conv == 'c') snprintf(buf, sizeof buf, (spec + "c").c_str(), (int)sv);
        else snprintf(buf, sizeof buf, (spec + "ll" + conv).c_str(), (long long)sv);
    } else if (strchr("fFeEgGaA", conv)) {
        snprintf(buf, sizeof buf, (spec + conv).c_str(), isFloat ? (double)f : (double)sv);
    } else if (conv == 'p') {
        snprintf(buf, sizeof buf, "%p", (void*)bits);
    } else if (conv == 's') {
        snprintf(buf, sizeof buf, (spec + "s").c_str(), "(device string)");  // ponytail: strings aren't copied
    } else {
        return spec + conv;
    }
    return buf;
}

static void printRecord(const char* fmt, const uint32_t* args, unsigned nargs) {
    std::string out;
    unsigned k = 0;
    for (const char* p = fmt; *p;) {
        if (*p != '%') {
            out += *p++;
        } else if (p[1] == '%') {
            out += '%';
            p += 2;
        } else {
            const char* start = p++;
            while (*p && strchr("-+ #0", *p)) p++;
            while (isdigit((unsigned char)*p) || *p == '.') p++;
            while (*p && strchr("hlLqjzt", *p)) p++;
            char conv = *p ? *p++ : 0;
            std::string spec(start, p);
            out += k < nargs ? formatOne(spec, conv, args + 3 * k++) : spec;
        }
    }
    fputs(out.c_str(), stdout);
}

// Print what kernels recorded, once no kernel can still be writing; a failed
// device assert becomes cudaErrorAssert.
static void drainDeviceOutput() {
    if (!statusBuf) return;
    for (CUstream_st* s : streams)
        if (busy(s)) return;
    uint32_t* w = (uint32_t*)statusBuf.contents;
    uint32_t used = std::min(w[1], kPrintfWords);
    for (uint32_t at = 0; at + 2 <= used;) {
        const uint32_t* r = w + 2 + at;
        if (at + 2 + 3 * r[1] > used) break;
        auto f = formats.find(r[0]);
        if (f != formats.end()) printRecord(f->second, r + 2, r[1]);
        at += 2 + 3 * r[1];
    }
    if (used) fflush(stdout);
    w[1] = 0;
    if (w[0]) {
        w[0] = 0;
        asyncError.store(cudaErrorAssert);
    }
}

static cudaError_t collectAsyncError() {
    drainDeviceOutput();
    int e = asyncError.exchange(cudaSuccess);
    if (e != cudaSuccess) lastError = stickyError = (cudaError_t)e;
    return stickyError;  // not lastError: a failed synchronous call earlier is not a sync's business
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

// Wraps [ptr, ptr + need). macOS splits big anonymous allocations into VM map
// entries of at most 128 MB, so adjacent entries are merged to cover the range.
static id<MTLBuffer> wrapHost(const void* ptr, NSUInteger* offset, size_t need) {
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
    while (addr + size < (mach_vm_address_t)ptr + need) {
        mach_vm_address_t next = addr + size;
        mach_vm_size_t more = 0;
        natural_t d = 0;
        vm_region_submap_info_data_64_t ni;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &next, &more, &d, (vm_region_recurse_info_t)&ni, &count) !=
                KERN_SUCCESS ||
            next != addr + size || ni.is_submap)
            return nil;  // hole or submap: not one wrappable range
        size += more;
    }
    size = std::min<mach_vm_size_t>(size, dev.maxBufferLength & ~(mach_vm_size_t)(vm_page_size - 1));
    uintptr_t start = (uintptr_t)addr, p = (uintptr_t)ptr;
    if (p + need > start + size) return nil;

    auto it = hostWraps.find(start);
    if (it != hostWraps.end() && it->second.size >= p + need - start && it->second.object == info.object_id) {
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

// The buffer holding [ptr, ptr + need), or nil.
static id<MTLBuffer> resolve(const void* ptr, NSUInteger* offset, size_t need = 1) {
    if (id<MTLBuffer> b = findBuffer(ptr, offset)) return *offset + need <= b.length ? b : nil;
    return wrapHost(ptr, offset, need);
}

// ---- shareable memory ----
// cudaMalloc memory and interprocess events live in named POSIX shared memory, so
// IPC handles can name them to other processes (macOS has no anonymous shareable
// memory to pass instead). ponytail: names of a process that crashes stay until
// reboot; cudaFree, cudaEventDestroy and normal exit unlink them.
static std::map<uintptr_t, std::string> shmNames;   // mapping we created -> its name
static std::map<uintptr_t, size_t> ipcOpened;       // cudaIpcOpenMemHandle mappings

static std::string shmName(char kind) {
    static std::atomic<unsigned> seq{0};
    char n[32];  // macOS allows 31 characters
    snprintf(n, sizeof n, "/silly%c.%d.%u", kind, getpid(), ++seq);
    return n;
}

static void* shmMap(const std::string& name, size_t size, bool create) {
    int fd = shm_open(name.c_str(), O_RDWR | (create ? O_CREAT | O_EXCL : 0), 0600);
    if (fd < 0) return nullptr;
    void* p = !create || ftruncate(fd, size) == 0 ? mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
                                                  : MAP_FAILED;
    close(fd);
    if (p != MAP_FAILED) return p;
    if (create) shm_unlink(name.c_str());
    return nullptr;
}

static void* shmCreate(size_t size, char kind) {
    static bool cleanup = (atexit([] { for (auto& n : shmNames) shm_unlink(n.second.c_str()); }), true);
    (void)cleanup;
    std::string name = shmName(kind);
    void* p = shmMap(name, size, true);
    if (p) shmNames[(uintptr_t)p] = name;
    return p;
}

static void shmUnlink(void* p) {
    auto it = shmNames.find((uintptr_t)p);
    if (it == shmNames.end()) return;
    shm_unlink(it->second.c_str());
    shmNames.erase(it);
}

static id<MTLBuffer> wrapMapping(void* p, size_t len) {
    return [dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared
                             deallocator:^(void* q, NSUInteger n) { munmap(q, n); }];
}

cudaError_t cudaMalloc(void** ptr, size_t size) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    size_t len = (std::max<size_t>(size, 1) + vm_page_size - 1) & ~(size_t)(vm_page_size - 1);
    id<MTLBuffer> b = nil;
    if (void* p = shmCreate(len, 'm')) {
        b = wrapMapping(p, len);
        if (!b) {
            shmUnlink(p);
            munmap(p, len);
        }
    }
    if (!b) b = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];  // works, can't be shared
    if (!b) return fail(cudaErrorMemoryAllocation);
    *ptr = b.contents;
    buffers[(uintptr_t)*ptr] = b;
    return cudaSuccess;
}

// No sync needed: command buffers keep the buffers they use alive.
cudaError_t cudaFree(void* ptr) {
    LOCK;
    if (!ptr) return cudaSuccess;
    if (ipcOpened.count((uintptr_t)ptr)) return fail(cudaErrorInvalidValue);  // cudaIpcCloseMemHandle's job
    shmUnlink(ptr);
    return buffers.erase((uintptr_t)ptr) ? cudaSuccess : fail(cudaErrorInvalidValue);
}

struct IpcMem {
    char name[32];
    uint64_t size;
};
static_assert(sizeof(IpcMem) <= sizeof(cudaIpcMemHandle_t), "handle layout");

cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* ptr) {
    LOCK;
    if (!handle) return fail(cudaErrorInvalidValue);
    auto b = buffers.find((uintptr_t)ptr);
    auto n = shmNames.find((uintptr_t)ptr);
    if (b == buffers.end()) return fail(cudaErrorInvalidValue);  // takes the cudaMalloc base pointer
    if (n == shmNames.end()) return fail(cudaErrorNotSupported);  // fell back to unshared memory
    IpcMem m = {};
    snprintf(m.name, sizeof m.name, "%s", n->second.c_str());
    m.size = b->second.length;
    memset(handle, 0, sizeof *handle);
    memcpy(handle->reserved, &m, sizeof m);
    return cudaSuccess;
}

cudaError_t cudaIpcOpenMemHandle(void** ptr, cudaIpcMemHandle_t handle, unsigned) {
    LOCK;
    if (!ptr) return fail(cudaErrorInvalidValue);
    if (!init()) return fail(cudaErrorNoDevice);
    IpcMem m;
    memcpy(&m, handle.reserved, sizeof m);
    m.name[sizeof m.name - 1] = 0;
    void* p = m.size ? shmMap(m.name, m.size, false) : nullptr;
    if (!p) return fail(cudaErrorMapBufferObjectFailed);  // freed, or not a handle
    id<MTLBuffer> b = wrapMapping(p, m.size);
    if (!b) {
        munmap(p, m.size);
        return fail(cudaErrorMapBufferObjectFailed);
    }
    buffers[(uintptr_t)p] = b;
    ipcOpened[(uintptr_t)p] = m.size;
    *ptr = p;
    return cudaSuccess;
}

cudaError_t cudaIpcCloseMemHandle(void* ptr) {
    LOCK;
    if (!ipcOpened.erase((uintptr_t)ptr)) return fail(cudaErrorInvalidValue);
    buffers.erase((uintptr_t)ptr);  // unmapped once in-flight work using it is done
    return cudaSuccess;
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
            bd = resolve(dst, &od, n);
            bs = resolve(src, &os, n);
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
        id<MTLBuffer> b = ((uintptr_t)ptr | n) % 4 == 0 ? resolve(ptr, &off, n) : nil;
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

// ---- pitched memory and 2D copies ----
// Device memory is host-visible, so synchronous 2D copies wait for the legacy
// stream (like cudaMemcpy) and then let the CPU copy the rows.

static bool waitLegacy() {
    Wait w;
    {
        LOCK;
        if (!init()) return false;
        w = flush(legacy);
    }
    waitFor(w);
    return true;
}

cudaError_t cudaMallocPitch(void** ptr, size_t* pitch, size_t widthBytes, size_t height) {
    *pitch = (widthBytes + 255) & ~(size_t)255;  // Metal linear textures want aligned rows
    return cudaMalloc(ptr, *pitch * (height ? height : 1));
}

cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t widthBytes, size_t height,
                         cudaMemcpyKind) {
    if (widthBytes > dpitch || widthBytes > spitch) return fail(cudaErrorInvalidValue);
    if (!waitLegacy()) return fail(cudaErrorNoDevice);
    for (size_t y = 0; y < height; y++) memcpy((char*)dst + y * dpitch, (const char*)src + y * spitch, widthBytes);
    return cudaSuccess;
}

cudaError_t cudaMemset2D(void* ptr, size_t pitch, int value, size_t widthBytes, size_t height) {
    if (widthBytes > pitch) return fail(cudaErrorInvalidValue);
    if (!waitLegacy()) return fail(cudaErrorNoDevice);
    for (size_t y = 0; y < height; y++) memset((char*)ptr + y * pitch, value, widthBytes);
    return cudaSuccess;
}

// ---- CUDA arrays, textures, surfaces ----

struct CUarray_st {
    id<MTLTexture> tex;
    cudaChannelFormatDesc desc;
    size_t elem;  // bytes per element
};
struct CUtexObject_st {
    id<MTLTexture> tex;
    id<MTLSamplerState> smp;
    uint32_t normalized;  // kernels divide unnormalized coordinates by the size
};
struct CUsurfObject_st {
    id<MTLTexture> tex;
};

static int channels(const cudaChannelFormatDesc& d) { return (d.x > 0) + (d.y > 0) + (d.z > 0) + (d.w > 0); }

// normalized: integer formats read as [0,1] / [-1,1] floats (cudaReadModeNormalizedFloat).
static MTLPixelFormat pixelFormat(const cudaChannelFormatDesc& d, bool normalized) {
    int n = channels(d), slot = n == 1 ? 0 : n == 2 ? 1 : n == 4 ? 2 : -1;
    if (slot < 0) return MTLPixelFormatInvalid;  // Metal has no 3-channel formats
    static const MTLPixelFormat f16[] = {MTLPixelFormatR16Float, MTLPixelFormatRG16Float, MTLPixelFormatRGBA16Float};
    static const MTLPixelFormat f32[] = {MTLPixelFormatR32Float, MTLPixelFormatRG32Float, MTLPixelFormatRGBA32Float};
    static const MTLPixelFormat s8[] = {MTLPixelFormatR8Sint, MTLPixelFormatRG8Sint, MTLPixelFormatRGBA8Sint};
    static const MTLPixelFormat s8n[] = {MTLPixelFormatR8Snorm, MTLPixelFormatRG8Snorm, MTLPixelFormatRGBA8Snorm};
    static const MTLPixelFormat u8[] = {MTLPixelFormatR8Uint, MTLPixelFormatRG8Uint, MTLPixelFormatRGBA8Uint};
    static const MTLPixelFormat u8n[] = {MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm, MTLPixelFormatRGBA8Unorm};
    static const MTLPixelFormat s16[] = {MTLPixelFormatR16Sint, MTLPixelFormatRG16Sint, MTLPixelFormatRGBA16Sint};
    static const MTLPixelFormat s16n[] = {MTLPixelFormatR16Snorm, MTLPixelFormatRG16Snorm, MTLPixelFormatRGBA16Snorm};
    static const MTLPixelFormat u16[] = {MTLPixelFormatR16Uint, MTLPixelFormatRG16Uint, MTLPixelFormatRGBA16Uint};
    static const MTLPixelFormat u16n[] = {MTLPixelFormatR16Unorm, MTLPixelFormatRG16Unorm, MTLPixelFormatRGBA16Unorm};
    static const MTLPixelFormat s32[] = {MTLPixelFormatR32Sint, MTLPixelFormatRG32Sint, MTLPixelFormatRGBA32Sint};
    static const MTLPixelFormat u32[] = {MTLPixelFormatR32Uint, MTLPixelFormatRG32Uint, MTLPixelFormatRGBA32Uint};
    switch (d.f) {
        case cudaChannelFormatKindFloat:
            return d.x == 16 ? f16[slot] : d.x == 32 ? f32[slot] : MTLPixelFormatInvalid;
        case cudaChannelFormatKindSigned:
            return d.x == 8 ? (normalized ? s8n : s8)[slot] : d.x == 16 ? (normalized ? s16n : s16)[slot]
                   : d.x == 32 ? s32[slot] : MTLPixelFormatInvalid;
        case cudaChannelFormatKindUnsigned:
            return d.x == 8 ? (normalized ? u8n : u8)[slot] : d.x == 16 ? (normalized ? u16n : u16)[slot]
                   : d.x == 32 ? u32[slot] : MTLPixelFormatInvalid;
        default:
            return MTLPixelFormatInvalid;
    }
}

static cudaError_t newArray(cudaArray_t* a, const cudaChannelFormatDesc* desc, MTLTextureType type, size_t w,
                            size_t h, size_t d, size_t layers) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    MTLPixelFormat fmt = pixelFormat(*desc, false);
    if (!a || fmt == MTLPixelFormatInvalid || !w) return fail(cudaErrorInvalidValue);
    MTLTextureDescriptor* td = [MTLTextureDescriptor new];
    td.textureType = type;
    td.pixelFormat = fmt;
    td.width = w;
    td.height = h ? h : 1;
    td.depth = d ? d : 1;
    td.arrayLength = layers ? layers : 1;
    td.storageMode = MTLStorageModeShared;  // unified memory: the CPU copies in and out directly
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    if (!t) return fail(cudaErrorMemoryAllocation);
    *a = new CUarray_st{t, *desc, (size_t)channels(*desc) * desc->x / 8};
    return cudaSuccess;
}

cudaError_t cudaMallocArray(cudaArray_t* a, const cudaChannelFormatDesc* desc, size_t width, size_t height, unsigned) {
    return newArray(a, desc, height ? MTLTextureType2D : MTLTextureType1D, width, height, 0, 0);
}

cudaError_t cudaMalloc3DArray(cudaArray_t* a, const cudaChannelFormatDesc* desc, cudaExtent e, unsigned flags) {
    if (flags & cudaArrayCubemap) {
        if (e.width != e.height || !e.depth || e.depth % 6) return fail(cudaErrorInvalidValue);
        bool layered = flags & cudaArrayLayered;
        return newArray(a, desc, layered ? MTLTextureTypeCubeArray : MTLTextureTypeCube, e.width, e.width, 0,
                        layered ? e.depth / 6 : 0);
    }
    if (flags & cudaArrayLayered)
        return newArray(a, desc, e.height ? MTLTextureType2DArray : MTLTextureType1DArray, e.width, e.height, 0,
                        e.depth);
    if (e.depth) return newArray(a, desc, MTLTextureType3D, e.width, e.height, e.depth, 0);
    return newArray(a, desc, e.height ? MTLTextureType2D : MTLTextureType1D, e.width, e.height, 0, 0);
}

cudaError_t cudaFreeArray(cudaArray_t a) {
    LOCK;
    delete a;  // command buffers retain the texture until the GPU is done with it
    return cudaSuccess;
}

// Copy a 2D block between host-visible memory and slice `slice` of an array.
static cudaError_t arrayBlock(cudaArray_t a, size_t x, size_t y, size_t z, size_t slice, size_t w, size_t h,
                             size_t d, void* mem, size_t pitch, size_t imageBytes, bool toArray) {
    if (!a) return fail(cudaErrorInvalidValue);
    id<MTLTexture> t = a->tex;
    if (x + w > t.width || y + h > t.height || z + d > t.depth || slice >= t.arrayLength * (t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? 6 : 1))
        return fail(cudaErrorInvalidValue);
    MTLRegion r = MTLRegionMake3D(x, y, z, w, h, d);
    if (toArray)
        [t replaceRegion:r mipmapLevel:0 slice:slice withBytes:mem bytesPerRow:pitch bytesPerImage:imageBytes];
    else
        [t getBytes:mem bytesPerRow:pitch bytesPerImage:imageBytes fromRegion:r mipmapLevel:0 slice:slice];
    return cudaSuccess;
}

// cudaMemcpyToArray/FromArray treat the array as rows of width*elem bytes and
// copy `count` bytes starting at (wOffset, hOffset), wrapping across rows.
static cudaError_t arrayLinear(cudaArray_t a, size_t wOff, size_t row, void* mem, size_t count, bool toArray) {
    if (!a || wOff % a->elem || count % a->elem) return fail(cudaErrorInvalidValue);
    if (!waitLegacy()) return fail(cudaErrorNoDevice);
    size_t rowBytes = a->tex.width * a->elem;
    char* p = (char*)mem;
    while (count) {
        size_t n = std::min(count, rowBytes - wOff);
        size_t rows = wOff == 0 ? count / rowBytes : 0;
        cudaError_t e = rows ? arrayBlock(a, 0, row, 0, 0, a->tex.width, rows, 1, p, rowBytes, 0, toArray)
                             : arrayBlock(a, wOff / a->elem, row, 0, 0, n / a->elem, 1, 1, p, rowBytes, 0, toArray);
        if (e != cudaSuccess) return e;
        size_t done = rows ? rows * rowBytes : n;
        p += done;
        count -= done;
        row += rows ? rows : 1;
        wOff = 0;
    }
    return cudaSuccess;
}

cudaError_t cudaMemcpyToArray(cudaArray_t dst, size_t wOff, size_t hOff, const void* src, size_t count, cudaMemcpyKind) {
    return arrayLinear(dst, wOff, hOff, (void*)src, count, true);
}

cudaError_t cudaMemcpyFromArray(void* dst, cudaArray_const_t src, size_t wOff, size_t hOff, size_t count,
                                cudaMemcpyKind) {
    return arrayLinear((cudaArray_t)src, wOff, hOff, dst, count, false);
}

cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOff, size_t hOff, const void* src, size_t spitch,
                                size_t widthBytes, size_t height, cudaMemcpyKind) {
    if (!dst || wOff % dst->elem || widthBytes % dst->elem) return fail(cudaErrorInvalidValue);
    if (!waitLegacy()) return fail(cudaErrorNoDevice);
    return arrayBlock(dst, wOff / dst->elem, hOff, 0, 0, widthBytes / dst->elem, height, 1, (void*)src, spitch, 0, true);
}

cudaError_t cudaMemcpy2DFromArray(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOff, size_t hOff,
                                  size_t widthBytes, size_t height, cudaMemcpyKind) {
    cudaArray_t a = (cudaArray_t)src;
    if (!a || wOff % a->elem || widthBytes % a->elem) return fail(cudaErrorInvalidValue);
    if (!waitLegacy()) return fail(cudaErrorNoDevice);
    return arrayBlock(a, wOff / a->elem, hOff, 0, 0, widthBytes / a->elem, height, 1, dst, dpitch, 0, false);
}

cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p) {
    if (!p || (p->srcArray && p->dstArray)) return fail(cudaErrorNotSupported);  // ponytail: array-to-array
    if (!waitLegacy()) return fail(cudaErrorNoDevice);
    cudaExtent e = p->extent;
    size_t depth = e.depth ? e.depth : 1, height = e.height ? e.height : 1;
    if (!p->srcArray && !p->dstArray) {  // pitched memory to pitched memory: extent.width is in bytes
        const cudaPitchedPtr &s = p->srcPtr, &d = p->dstPtr;
        for (size_t z = 0; z < depth; z++)
            for (size_t y = 0; y < height; y++)
                memcpy((char*)d.ptr + ((z + p->dstPos.z) * d.ysize + y + p->dstPos.y) * d.pitch + p->dstPos.x,
                       (const char*)s.ptr + ((z + p->srcPos.z) * s.ysize + y + p->srcPos.y) * s.pitch + p->srcPos.x,
                       e.width);
        return cudaSuccess;
    }
    bool toArray = p->dstArray != nullptr;
    cudaArray_t a = toArray ? p->dstArray : p->srcArray;
    const cudaPitchedPtr& m = toArray ? p->srcPtr : p->dstPtr;
    const cudaPos& ap = toArray ? p->dstPos : p->srcPos;
    const cudaPos& mp = toArray ? p->srcPos : p->dstPos;
    size_t image = m.pitch * m.ysize;
    char* base = (char*)m.ptr + mp.z * image + mp.y * m.pitch + mp.x;
    if (a->tex.textureType == MTLTextureType3D)
        return arrayBlock(a, ap.x, ap.y, ap.z, 0, e.width, height, depth, base, m.pitch, image, toArray);
    for (size_t z = 0; z < depth; z++) {  // layered and cubemap arrays: one slice per layer/face
        cudaError_t r = arrayBlock(a, ap.x, ap.y, 0, ap.z + z, e.width, height, 1, base + z * image, m.pitch, 0, toArray);
        if (r != cudaSuccess) return r;
    }
    return cudaSuccess;
}

static MTLSamplerAddressMode addressMode(cudaTextureAddressMode m) {
    switch (m) {
        case cudaAddressModeWrap: return MTLSamplerAddressModeRepeat;
        case cudaAddressModeMirror: return MTLSamplerAddressModeMirrorRepeat;
        case cudaAddressModeBorder: return MTLSamplerAddressModeClampToZero;
        default: return MTLSamplerAddressModeClampToEdge;
    }
}

// The texture a resource describes; pitched and linear memory get a texture
// view of their buffer (no copy, so kernels see later writes).
static id<MTLTexture> resourceTexture(const cudaResourceDesc* r, bool normalizedRead) {
    if (r->resType == cudaResourceTypeArray) {
        cudaArray_t a = r->res.array.array;
        if (!a) return nil;
        MTLPixelFormat want = pixelFormat(a->desc, normalizedRead);
        return want == a->tex.pixelFormat ? a->tex : [a->tex newTextureViewWithPixelFormat:want];
    }
    bool pitched = r->resType == cudaResourceTypePitch2D;
    if (!pitched && r->resType != cudaResourceTypeLinear) return nil;
    const void* ptr = pitched ? r->res.pitch2D.devPtr : r->res.linear.devPtr;
    const cudaChannelFormatDesc& desc = pitched ? r->res.pitch2D.desc : r->res.linear.desc;
    MTLPixelFormat fmt = pixelFormat(desc, normalizedRead);
    NSUInteger off = 0;
    id<MTLBuffer> buf = findBuffer(ptr, &off);
    if (!buf || fmt == MTLPixelFormatInvalid) return nil;
    NSUInteger align = [dev minimumLinearTextureAlignmentForPixelFormat:fmt];
    size_t elem = (size_t)channels(desc) * desc.x / 8;
    size_t pitch = pitched ? r->res.pitch2D.pitchInBytes : r->res.linear.sizeInBytes;
    if (off % align || (pitched && pitch % align)) {
        fprintf(stderr, "sillyCUDA: texture memory must be %lu-byte aligned (use cudaMallocPitch)\n", (unsigned long)align);
        return nil;
    }
    MTLTextureDescriptor* td =
        pitched ? [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:r->res.pitch2D.width
                                                                    height:r->res.pitch2D.height mipmapped:NO]
                : [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:fmt width:pitch / elem
                                                               resourceOptions:buf.resourceOptions
                                                                         usage:MTLTextureUsageShaderRead];
    td.storageMode = buf.storageMode;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    size_t rowBytes = pitched ? pitch : ((pitch + align - 1) / align) * align;
    return [buf newTextureWithDescriptor:td offset:off bytesPerRow:rowBytes];
}

cudaError_t cudaCreateTextureObject(cudaTextureObject_t* t, const cudaResourceDesc* res, const cudaTextureDesc* td,
                                    const void*) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    if (!t || !res || !td) return fail(cudaErrorInvalidValue);
    id<MTLTexture> tex = resourceTexture(res, td->readMode == cudaReadModeNormalizedFloat);
    if (!tex) return fail(cudaErrorInvalidValue);
    MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
    bool linear = td->filterMode == cudaFilterModeLinear;
    if (linear && !dev.supports32BitFloatFiltering &&
        (tex.pixelFormat == MTLPixelFormatR32Float || tex.pixelFormat == MTLPixelFormatRG32Float ||
         tex.pixelFormat == MTLPixelFormatRGBA32Float)) {
        fprintf(stderr, "sillyCUDA: this GPU can't filter 32-bit float textures; using point sampling\n");
        linear = false;
    }
    sd.minFilter = sd.magFilter = linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    sd.sAddressMode = addressMode(td->addressMode[0]);
    sd.tAddressMode = addressMode(td->addressMode[1]);
    sd.rAddressMode = addressMode(td->addressMode[2]);
    sd.normalizedCoordinates = YES;  // kernels normalize CUDA's texel coordinates themselves
    *t = new CUtexObject_st{tex, [dev newSamplerStateWithDescriptor:sd], (uint32_t)(td->normalizedCoords != 0)};
    return cudaSuccess;
}

cudaError_t cudaDestroyTextureObject(cudaTextureObject_t t) {
    LOCK;
    delete t;
    return cudaSuccess;
}

cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t* s, const cudaResourceDesc* res) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    id<MTLTexture> tex = s && res ? resourceTexture(res, false) : nil;
    if (!tex) return fail(cudaErrorInvalidValue);
    *s = new CUsurfObject_st{tex};
    return cudaSuccess;
}

cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t s) {
    LOCK;
    delete s;
    return cudaSuccess;
}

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
    for (auto it = shmNames.begin(); it != shmNames.end();) {  // the freed allocations' names
        if (it->second.compare(0, 7, "/sillym")) { ++it; continue; }
        shm_unlink(it->second.c_str());
        it = shmNames.erase(it);
    }
    ipcOpened.clear();
    lastError = stickyError = cudaSuccess;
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
    return busy(s) ? cudaErrorNotReady : collectAsyncError();  // finished work may have failed
}

cudaError_t cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t e, unsigned) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    if (!e) return fail(cudaErrorInvalidResourceHandle);
    CUstream_st* s = S(st);
    if (e->ipc) {  // gate the stream on a local event that a polling thread opens
        IpcEventPage* page = e->ipc;
        uint64_t target = page->recorded.load();
        if (page->completed.load() >= target) return cudaSuccess;
        id<MTLSharedEvent> gate = [dev newSharedEvent];
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            ipcWait(page, target);
            gate.signaledValue = 1;
        });
        ensureOpen(s);
        endCompute(s);
        [s->open encodeWaitForEvent:gate value:1];
        return cudaSuccess;
    }
    if (!e->ev) return cudaSuccess;  // never recorded: nothing to wait for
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

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned flags) {
    if (!e) return fail(cudaErrorInvalidValue);
    if (!(flags & cudaEventInterprocess)) return cudaEventCreate(e);
    LOCK;
    void* page = shmCreate(sizeof(IpcEventPage), 'e');  // zero-filled: nothing recorded
    if (!page) return fail(cudaErrorMemoryAllocation);
    *e = new CUevent_st;
    (*e)->ipc = (IpcEventPage*)page;
    return cudaSuccess;
}

cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t e) {
    LOCK;
    if (!handle || !e) return fail(cudaErrorInvalidResourceHandle);
    auto n = shmNames.find((uintptr_t)e->ipc);
    if (!e->ipc || n == shmNames.end()) return fail(cudaErrorInvalidResourceHandle);  // not ours, or not IPC
    memset(handle, 0, sizeof *handle);
    snprintf(handle->reserved, sizeof handle->reserved, "%s", n->second.c_str());
    return cudaSuccess;
}

cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* e, cudaIpcEventHandle_t handle) {
    if (!e) return fail(cudaErrorInvalidValue);
    char name[sizeof handle.reserved];
    memcpy(name, handle.reserved, sizeof name);
    name[sizeof name - 1] = 0;
    void* page = shmMap(name, sizeof(IpcEventPage), false);
    if (!page) return fail(cudaErrorInvalidResourceHandle);
    *e = new CUevent_st;
    (*e)->ipc = (IpcEventPage*)page;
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
    IpcEventPage* page = e->ipc;
    uint64_t seq = page ? ++page->recorded : 0;
    [s->open addCompletedHandler:^(id<MTLCommandBuffer>) {
        if (e->gen.load() == gen) e->ms.store(hostMs());
        if (page) {  // raise `completed` to seq; records from elsewhere may finish out of order
            uint64_t c = page->completed.load();
            while (c < seq && !page->completed.compare_exchange_weak(c, seq)) {}
        }
    }];
    submit(s);
    e->ev = s->done;
    e->value = s->signaled;
    e->cb = s->last;
    return cudaSuccess;
}

static bool eventDone(cudaEvent_t e) { return !e->ev || e->ev.signaledValue >= e->value; }

// This process's last record of e.
static void syncLocal(cudaEvent_t e) {
    Wait w;
    {
        LOCK;
        w = {e->ev, e->value, e->cb};
    }
    waitFor(w);
    while (w.cb && e->ms.load() == 0) {}  // completion handler stamps the time right after
}

cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    if (!e) return fail(cudaErrorInvalidResourceHandle);
    if (e->ipc) ipcWait(e->ipc, e->ipc->recorded.load());
    syncLocal(e);
    return cudaSuccess;
}

cudaError_t cudaEventQuery(cudaEvent_t e) {
    LOCK;
    if (!e) return fail(cudaErrorInvalidResourceHandle);
    if (e->ipc && e->ipc->completed.load() < e->ipc->recorded.load()) return cudaErrorNotReady;
    return eventDone(e) ? collectAsyncError() : cudaErrorNotReady;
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
    syncLocal(e);  // its completion handlers still point at it (not at other processes' records)
    if (e->ipc) {
        LOCK;
        shmUnlink(e->ipc);  // the creator's; opened copies only drop their mapping...
        // ponytail: ...which stays mapped (one page): a gate thread may still be polling it.
    }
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
        NAME(cudaErrorLaunchFailure) NAME(cudaErrorAssert) NAME(cudaErrorNotSupported) NAME(cudaErrorMapBufferObjectFailed)
        NAME(cudaErrorInvalidGraphicsContext) NAME(cudaErrorAlreadyMapped) NAME(cudaErrorNotMapped)
        NAME(cudaErrorCooperativeLaunchTooLarge) NAME(cudaErrorInvalidDeviceFunction)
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
        case cudaErrorAssert: return "device-side assert triggered";
        case cudaErrorInvalidDeviceFunction: return "invalid device function";
        case cudaErrorNotSupported: return "operation not supported";
        case cudaErrorMapBufferObjectFailed: return "mapping of buffer object failed";
        case cudaErrorInvalidGraphicsContext: return "invalid OpenGL or DirectX context";
        case cudaErrorAlreadyMapped: return "resource already mapped";
        case cudaErrorNotMapped: return "resource not mapped";
        case cudaErrorCooperativeLaunchTooLarge: return "too many blocks in cooperative launch";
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
    p->maxTexture1D = 16384;  // Metal texture limits on Apple GPUs
    p->maxTexture1DLayered[0] = 16384; p->maxTexture1DLayered[1] = 2048;
    p->maxTexture2D[0] = p->maxTexture2D[1] = 16384;
    p->maxTexture2DLayered[0] = p->maxTexture2DLayered[1] = 16384; p->maxTexture2DLayered[2] = 2048;
    p->maxTexture3D[0] = p->maxTexture3D[1] = p->maxTexture3D[2] = 2048;
    p->textureAlignment = p->surfaceAlignment = 256;
    p->computePreemptionSupported = 1;
    uint64_t id = dev.registryID;  // stable per GPU
    memcpy(p->uuid.bytes, &id, sizeof id);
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
        case cudaDevAttrCooperativeLaunch: *value = 0; break;
        case cudaDevAttrManagedMemory: *value = p.managedMemory; break;
        case cudaDevAttrGpuOverlap: *value = p.deviceOverlap; break;
        case cudaDevAttrPageableMemoryAccess: *value = p.pageableMemoryAccess; break;
        case cudaDevAttrConcurrentManagedAccess: *value = p.concurrentManagedAccess; break;
        case cudaDevAttrMemoryClockRate: *value = p.memoryClockRate; break;
        case cudaDevAttrGlobalMemoryBusWidth: *value = p.memoryBusWidth; break;
        case cudaDevAttrL2CacheSize: *value = p.l2CacheSize; break;
        case cudaDevAttrMemoryPoolsSupported: *value = 1; break;
        case cudaDevAttrKernelExecTimeout: *value = p.kernelExecTimeoutEnabled; break;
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

cudaError_t silly_launch(silly_kernel& k, dim3 grid, dim3 block, size_t shared_bytes, cudaStream_t stream,
                         const silly_arg* args, size_t nargs) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    id<MTLComputePipelineState> pso = pipeline(k);
    if (!pso) return fail(cudaErrorInvalidKernelImage);
    if (k.nfmts && !formats.count(k.fmts[0].id))
        for (int f = 0; f < k.nfmts; f++) formats[k.fmts[f].id] = k.fmts[f].text;
    NSUInteger threads = (NSUInteger)block.x * block.y * block.z;
    NSUInteger shared = (shared_bytes + 15) & ~(NSUInteger)15;  // Metal wants multiples of 16
    if (!threads || !grid.x || !grid.y || !grid.z || threads > pso.maxTotalThreadsPerThreadgroup ||
        pso.staticThreadgroupMemoryLength + shared > dev.maxThreadgroupMemoryLength) {
        fprintf(stderr, "sillyCUDA: bad launch config for '%s' (%lu threads/block, %lu shared bytes)\n", k.name,
                (unsigned long)threads, (unsigned long)(pso.staticThreadgroupMemoryLength + shared));
        return fail(cudaErrorInvalidConfiguration);
    }

    // Resolve pointers before touching the encoder, so a bad arg leaves no half-encoded launch.
    id<MTLBuffer> bufs[30];
    NSUInteger offs[30];
    if (nargs > 30) {  // index 30 is the printf/assert buffer
        fprintf(stderr, "sillyCUDA: kernel '%s' has more than 30 arguments\n", k.name);
        return fail(cudaErrorInvalidValue);
    }
    NSUInteger i = 0;
    for (const silly_arg* ap = args; ap != args + nargs; ++ap) {
        const silly_arg& a = *ap;
        bufs[i] = nil;
        offs[i] = 0;
        if (a.kind == silly_texture || a.kind == silly_surface) {
            if (!*(void* const*)a.p) {
                fprintf(stderr, "sillyCUDA: kernel '%s' arg %lu is a null texture/surface\n", k.name, (unsigned long)i);
                return fail(cudaErrorInvalidValue);
            }
            if (a.kind == silly_texture && i >= 16) {  // Metal has 16 sampler slots
                fprintf(stderr, "sillyCUDA: kernel '%s': texture params must be among the first 16\n", k.name);
                return fail(cudaErrorInvalidValue);
            }
        } else if (a.kind == silly_pointer) {
            const void* ptr = *(const void* const*)a.p;
            // malloc_size: a whole host allocation, even one spanning several VM entries (0 if not malloc'd)
            if (ptr && !(bufs[i] = resolve(ptr, &offs[i], std::max<size_t>(1, malloc_size(ptr))))) {
                fprintf(stderr, "sillyCUDA: kernel '%s' arg %lu is not a valid pointer\n", k.name, (unsigned long)i);
                return fail(cudaErrorInvalidValue);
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
    for (const silly_arg* ap = args; ap != args + nargs; ++ap) {
        const silly_arg& a = *ap;
        if (a.kind == silly_texture) {
            CUtexObject_st* t = *(CUtexObject_st* const*)a.p;
            [enc setTexture:t->tex atIndex:i];
            [enc setSamplerState:t->smp atIndex:i];
            [enc setBytes:&t->normalized length:4 atIndex:i];
        } else if (a.kind == silly_surface) {
            [enc setTexture:(*(CUsurfObject_st* const*)a.p)->tex atIndex:i];
        } else if (a.kind == silly_pointer) {
            [enc setBuffer:bufs[i] offset:offs[i] atIndex:i];
        } else if (a.size <= 4096) {
            [enc setBytes:a.p length:a.size atIndex:i];
        } else {  // setBytes caps at 4 KB; big __constant__ arrays get a snapshot buffer
            [enc setBuffer:[dev newBufferWithBytes:a.p length:a.size options:MTLResourceStorageModeShared]
                    offset:0 atIndex:i];
        }
        ++i;
    }
    [enc setBuffer:statusBuf offset:0 atIndex:30];
    [enc dispatchThreadgroups:MTLSizeMake(grid.x, grid.y, grid.z)
        threadsPerThreadgroup:MTLSizeMake(block.x, block.y, block.z)];
    maybeSubmit(s);
    return cudaSuccess;
}

// For runtime libraries (cuBLAS): encodes Metal work on stream st, ordered with its
// kernels. Each [ptrs[i], ptrs[i] + sizes[i]) must lie in one buffer, else nothing
// is encoded and it returns false (callers then fall back to the CPU).
bool silly_encode(cudaStream_t st, int n, const void* const* ptrs, const size_t* sizes,
                  void (^encode)(id<MTLCommandBuffer>, NSArray<id<MTLBuffer>>*, const NSUInteger*)) {
    LOCK;
    if (!init()) return false;
    NSMutableArray<id<MTLBuffer>>* bufs = [NSMutableArray arrayWithCapacity:n];
    std::vector<NSUInteger> offs(n);
    for (int i = 0; i < n; i++) {
        id<MTLBuffer> b = resolve(ptrs[i], &offs[i], sizes[i]);
        if (!b) return false;
        [bufs addObject:b];
    }
    CUstream_st* s = S(st);
    begin(s);
    ensureOpen(s);
    endCompute(s);
    encode(s->open, bufs, offs.data());
    maybeSubmit(s);
    return true;
}

// Filled during static initialization of translated files: a function-local
// static is constructed on first use, whatever the TU init order.
static std::map<const void*, silly_kernel*>& registry() {
    static std::map<const void*, silly_kernel*> r;
    return r;
}

bool silly_register(silly_kernel* k, const void* host_fn) {
    registry()[host_fn] = k;
    return true;
}

static silly_kernel* kernelFor(const void* func) {
    auto it = registry().find(func);
    return it == registry().end() ? nullptr : it->second;
}

cudaError_t cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t s) {
    silly_kernel* kp = kernelFor(func);
    if (!kp) return fail(cudaErrorInvalidDeviceFunction);
    silly_kernel& k = *kp;
    std::vector<silly_arg> a;
    for (int i = 0; i < k.nparams; i++) a.push_back({args[i], k.params[i].size, k.params[i].kind});
    for (int i = 0; i < k.nsyms; i++) a.push_back(k.syms[i]);
    return silly_launch(k, grid, block, shared, s, a.data(), a.size());
}

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func) {
    LOCK;
    if (!init()) return fail(cudaErrorNoDevice);
    silly_kernel* k = kernelFor(func);
    id<MTLComputePipelineState> pso = k ? pipeline(*k) : nil;
    if (!pso) return fail(cudaErrorInvalidDeviceFunction);
    *attr = {};
    attr->sharedSizeBytes = pso.staticThreadgroupMemoryLength;
    attr->maxThreadsPerBlock = (int)pso.maxTotalThreadsPerThreadgroup;
    attr->maxDynamicSharedSizeBytes = (int)(dev.maxThreadgroupMemoryLength - pso.staticThreadgroupMemoryLength);
    attr->ptxVersion = attr->binaryVersion = 80;
    return cudaSuccess;
}
