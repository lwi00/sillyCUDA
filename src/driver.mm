// sillyCUDA driver API and NVRTC, on top of the runtime (runtime.mm).
//
// A module is the text `sillycc.py --module` writes: "SILLYMOD1\n" + JSON with
// each kernel's Metal source, optional precompiled library and parameter
// layout. There is one device and one implicit context.
#import <Foundation/Foundation.h>
#include "cuda.h"
#include "nvrtc.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifndef SILLY_TOOLS_DIR
#error "SILLY_TOOLS_DIR must point at sillyCUDA's tools/ (for NVRTC)"
#endif

static CUresult R(cudaError_t e) { return (CUresult)e; }  // same numbering

// ---- device and context ----

CUresult cuInit(unsigned) {
    int n = 0;
    return R(cudaGetDeviceCount(&n));
}
CUresult cuDriverGetVersion(int* v) { return R(cudaDriverGetVersion(v)); }
CUresult cuDeviceGetCount(int* n) { return R(cudaGetDeviceCount(n)); }
CUresult cuDeviceGet(CUdevice* d, int ordinal) {
    if (ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
    *d = 0;
    return CUDA_SUCCESS;
}
CUresult cuDeviceGetName(char* name, int len, CUdevice d) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, d);
    if (e == cudaSuccess) snprintf(name, len, "%s", p.name);
    return R(e);
}
CUresult cuDeviceTotalMem(size_t* bytes, CUdevice d) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, d);
    *bytes = p.totalGlobalMem;
    return R(e);
}
CUresult cuDeviceGetAttribute(int* v, CUdevice_attribute a, CUdevice d) {
    if (a == CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED) {
        *v = 0;
        return d == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
    }
    return R(cudaDeviceGetAttribute(v, a, d));
}
CUresult cuDeviceComputeCapability(int* major, int* minor, CUdevice d) {
    cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, d);
    return R(cudaDeviceGetAttribute(minor, cudaDevAttrComputeCapabilityMinor, d));
}
CUresult cuGetErrorString(CUresult e, const char** s) {
    *s = cudaGetErrorString((cudaError_t)e);
    return CUDA_SUCCESS;
}
CUresult cuGetErrorName(CUresult e, const char** s) {
    *s = cudaGetErrorName((cudaError_t)e);
    return CUDA_SUCCESS;
}

static CUcontext theContext = (CUcontext)0x1;  // opaque, never dereferenced
CUresult cuCtxCreate(CUcontext* c, CUctxCreateParams*, unsigned, CUdevice d) {
    *c = theContext;
    return d == 0 ? cuInit(0) : CUDA_ERROR_INVALID_DEVICE;
}
CUresult cuCtxDestroy(CUcontext) { return R(cudaDeviceSynchronize()); }
CUresult cuCtxSynchronize() { return R(cudaDeviceSynchronize()); }
CUresult cuCtxGetCurrent(CUcontext* c) {
    *c = theContext;
    return CUDA_SUCCESS;
}
CUresult cuCtxSetCurrent(CUcontext) { return CUDA_SUCCESS; }
CUresult cuCtxPushCurrent(CUcontext) { return CUDA_SUCCESS; }
CUresult cuCtxPopCurrent(CUcontext* c) {
    if (c) *c = theContext;
    return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext* c, CUdevice d) { return cuCtxCreate(c, nullptr, 0, d); }
CUresult cuDevicePrimaryCtxRelease(CUdevice) { return CUDA_SUCCESS; }

// ---- modules ----

struct CUfunc_st {
    silly_kernel k = {};
    std::string msl, name;
    std::vector<unsigned char> lib;
    std::vector<silly_param> params;
    std::vector<size_t> aligns;
    // Legacy launch state (cuFuncSetBlockShape, cuParamSet*, cuLaunchGrid).
    dim3 block;
    unsigned sharedBytes = 0;
    std::vector<unsigned char> paramBuf;
};

static std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

// Run a translator script (sillycc --module, ptx2msl) on `src`: the module text, or "" with `log` set.
typedef std::vector<std::pair<std::string, std::string>> Files;
static std::string translate(const char* script, const char* flag, const std::string& src, std::string name,
                             std::string& log, const Files& extra = {}) {
    char dir[] = "/tmp/sillycuda-jit-XXXXXX";
    if (!mkdtemp(dir)) {
        log = "cannot create a temporary directory";
        return "";
    }
    namespace fs = std::filesystem;
    std::string base = dir;
    // Names come from the application (NVRTC program and header names): keep them inside the
    // temporary directory, and pass them to the translator as arguments, never through a shell.
    auto inside = [&](const std::string& rel) {
        fs::path p = fs::path(rel).lexically_normal();
        return !rel.empty() && p.is_relative() && *p.begin() != "..";
    };
    for (auto& f : extra) {  // quoted #includes resolve here
        if (!inside(f.first)) continue;
        fs::path p = fs::path(base) / f.first;
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream(p) << f.second;
    }
    if (!inside(name)) name = "program.cu";
    std::string input = base + "/" + name, output = base + "/module", logPath = base + "/log";
    std::ofstream(input) << src;
    std::string scriptPath = std::string(SILLY_TOOLS_DIR "/") + script;
    std::vector<const char*> argv = {"/usr/bin/env", "python3", scriptPath.c_str()};
    if (*flag) argv.push_back(flag);
    argv.insert(argv.end(), {input.c_str(), "-o", output.c_str(), nullptr});
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, logPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    extern char** environ;
    pid_t pid;
    int status = -1;
    if (posix_spawn(&pid, argv[0], &actions, nullptr, (char* const*)argv.data(), environ) == 0)
        waitpid(pid, &status, 0);
    posix_spawn_file_actions_destroy(&actions);
    log = slurp(logPath);
    std::string out = WIFEXITED(status) && WEXITSTATUS(status) == 0 ? slurp(output) : "";
    std::error_code ec;
    fs::remove_all(base, ec);
    return out;
}

static std::string jitLog;  // last module load's compiler output, for CU_JIT_*_LOG_BUFFER
struct CUmod_st {
    std::map<std::string, std::unique_ptr<CUfunc_st>> fns;
    std::vector<std::string> formatTexts;
    std::vector<silly_format> formats;
};

CUresult cuModuleLoadData(CUmodule* m, const void* image) {
    const char* text = (const char*)image;
    static const char magic[] = "SILLYMOD1\n";
    jitLog.clear();
    if (!m || !text) return CUDA_ERROR_INVALID_VALUE;
    if (strncmp(text, magic, sizeof magic - 1)) {
        if (strstr(text, ".entry") && strstr(text, ".version")) {  // PTX: JIT it to Metal
            std::string mod = translate("ptx2msl.py", "", text, "module.ptx", jitLog);
            if (mod.empty()) {
                fprintf(stderr, "sillyCUDA: PTX JIT failed: %s", jitLog.c_str());
                return CUDA_ERROR_INVALID_PTX;
            }
            return cuModuleLoadData(m, mod.c_str());
        }
        fprintf(stderr, "sillyCUDA: not a sillyCUDA module or PTX (build kernels with `sillynvcc -fatbin`)\n");
        return CUDA_ERROR_INVALID_IMAGE;
    }
    NSData* json = [NSData dataWithBytes:text + sizeof magic - 1 length:strlen(text) - (sizeof magic - 1)];
    NSDictionary* root = [NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
    if (![root isKindOfClass:[NSDictionary class]]) return CUDA_ERROR_INVALID_IMAGE;
    auto mod = std::make_unique<CUmod_st>();
    NSDictionary* formats = root[@"formats"];
    for (NSString* key in formats) mod->formatTexts.push_back([formats[key] UTF8String]);
    unsigned i = 0;
    for (NSString* key in formats)  // texts are stable now: point at them
        mod->formats.push_back({(unsigned)strtoul(key.UTF8String, nullptr, 10), mod->formatTexts[i++].c_str()});
    NSDictionary* kernels = root[@"kernels"];
    for (NSString* name in kernels) {
        NSDictionary* k = kernels[name];
        auto f = std::make_unique<CUfunc_st>();
        f->name = name.UTF8String;
        f->msl = [k[@"msl"] UTF8String];
        if ([k[@"lib"] isKindOfClass:[NSString class]]) {
            NSData* lib = [[NSData alloc] initWithBase64EncodedString:k[@"lib"] options:0];
            f->lib.assign((const unsigned char*)lib.bytes, (const unsigned char*)lib.bytes + lib.length);
        }
        for (NSDictionary* p in k[@"params"]) {
            NSString* kind = p[@"kind"];
            silly_kind sk = [kind isEqualToString:@"pointer"]   ? silly_pointer
                            : [kind isEqualToString:@"texture"] ? silly_texture
                            : [kind isEqualToString:@"surface"] ? silly_surface
                                                                : silly_value;
            f->params.push_back({[p[@"size"] unsignedLongValue], sk});
            f->aligns.push_back([p[@"align"] unsignedLongValue]);
        }
        f->k.msl = f->msl.c_str();
        f->k.name = f->name.c_str();
        f->k.lib = f->lib.empty() ? nullptr : f->lib.data();
        f->k.lib_size = f->lib.size();
        f->k.fmts = mod->formats.data();
        f->k.nfmts = (int)mod->formats.size();
        f->k.params = f->params.data();
        f->k.nparams = (int)f->params.size();
        mod->fns[f->name] = std::move(f);
    }
    *m = mod.release();
    return CUDA_SUCCESS;
}

CUresult cuModuleLoadDataEx(CUmodule* m, const void* image, unsigned n, CUjit_option* options, void** values) {
    std::string saved;
    CUresult r = cuModuleLoadData(m, image);
    // Hand the compiler output back through the log-buffer options, like the real JIT.
    size_t infoSize = 0, errorSize = 0;
    char *info = nullptr, *error = nullptr;
    for (unsigned i = 0; options && values && i < n; i++) {
        size_t v = (size_t)values[i];
        switch (options[i]) {
            case CU_JIT_INFO_LOG_BUFFER: info = (char*)values[i]; break;
            case CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: infoSize = v; break;
            case CU_JIT_ERROR_LOG_BUFFER: error = (char*)values[i]; break;
            case CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: errorSize = v; break;
            default: break;  // register limits, optimization levels: Metal decides
        }
    }
    if (info && infoSize) snprintf(info, infoSize, "%s", r == CUDA_SUCCESS ? jitLog.c_str() : "");
    if (error && errorSize) snprintf(error, errorSize, "%s", r == CUDA_SUCCESS ? "" : jitLog.c_str());
    return r;
}

CUresult cuModuleLoad(CUmodule* m, const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return CUDA_ERROR_FILE_NOT_FOUND;
    std::ostringstream text;
    text << in.rdbuf();
    return cuModuleLoadData(m, text.str().c_str());
}

// ponytail: like CUDA, functions die with their module; in-flight launches keep
// their pipeline alive, but a still-queued kernel must not outlive the unload.
CUresult cuModuleUnload(CUmodule m) {
    cudaDeviceSynchronize();
    delete m;
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction* f, CUmodule m, const char* name) {
    if (!m || !f || !name) return CUDA_ERROR_INVALID_VALUE;
    auto it = m->fns.find(name);
    if (it == m->fns.end()) return CUDA_ERROR_NOT_FOUND;
    *f = it->second.get();
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned sharedBytes, CUstream s, void** params, void** extra) {
    if (!f) return CUDA_ERROR_INVALID_HANDLE;
    std::vector<silly_arg> args;
    if (params) {
        for (size_t i = 0; i < f->params.size(); i++) args.push_back({params[i], f->params[i].size, f->params[i].kind});
    } else if (extra) {  // one packed buffer, each param at its natural alignment
        const char* buf = nullptr;
        size_t size = 0;
        for (void** e = extra; *e != CU_LAUNCH_PARAM_END; e += 2) {
            if (e[0] == CU_LAUNCH_PARAM_BUFFER_POINTER) buf = (const char*)e[1];
            else if (e[0] == CU_LAUNCH_PARAM_BUFFER_SIZE) size = *(size_t*)e[1];
            else return CUDA_ERROR_INVALID_VALUE;
        }
        size_t off = 0;
        for (size_t i = 0; i < f->params.size(); i++) {
            off = (off + f->aligns[i] - 1) / f->aligns[i] * f->aligns[i];
            if (!buf || off + f->params[i].size > size) return CUDA_ERROR_INVALID_VALUE;
            args.push_back({buf + off, f->params[i].size, f->params[i].kind});
            off += f->params[i].size;
        }
    } else if (!f->params.empty()) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return R(silly_launch(f->k, dim3(gx, gy, gz), dim3(bx, by, bz), sharedBytes, s, args.data(), args.size()));
}

// ---- legacy launch API ----

CUresult cuFuncSetBlockShape(CUfunction f, int x, int y, int z) {
    if (!f || x < 1 || y < 1 || z < 1) return CUDA_ERROR_INVALID_VALUE;
    f->block = dim3(x, y, z);
    return CUDA_SUCCESS;
}
CUresult cuFuncSetSharedSize(CUfunction f, unsigned bytes) {
    if (!f) return CUDA_ERROR_INVALID_HANDLE;
    f->sharedBytes = bytes;
    return CUDA_SUCCESS;
}
CUresult cuParamSetSize(CUfunction f, unsigned bytes) {
    if (!f) return CUDA_ERROR_INVALID_HANDLE;
    f->paramBuf.resize(bytes);
    return CUDA_SUCCESS;
}
CUresult cuParamSetv(CUfunction f, int offset, void* p, unsigned bytes) {
    if (!f || offset < 0 || (!p && bytes)) return CUDA_ERROR_INVALID_VALUE;
    if (f->paramBuf.size() < offset + bytes) f->paramBuf.resize(offset + bytes);
    memcpy(f->paramBuf.data() + offset, p, bytes);
    return CUDA_SUCCESS;
}
CUresult cuParamSeti(CUfunction f, int offset, unsigned value) { return cuParamSetv(f, offset, &value, sizeof value); }
CUresult cuParamSetf(CUfunction f, int offset, float value) { return cuParamSetv(f, offset, &value, sizeof value); }
CUresult cuLaunchGridAsync(CUfunction f, int gx, int gy, CUstream s) {
    if (!f) return CUDA_ERROR_INVALID_HANDLE;
    size_t size = f->paramBuf.size();
    void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, f->paramBuf.data(), CU_LAUNCH_PARAM_BUFFER_SIZE, &size,
                     CU_LAUNCH_PARAM_END};
    return cuLaunchKernel(f, gx, gy, 1, f->block.x, f->block.y, f->block.z, f->sharedBytes, s, nullptr,
                          f->params.empty() ? nullptr : extra);
}
CUresult cuLaunchGrid(CUfunction f, int gx, int gy) { return cuLaunchGridAsync(f, gx, gy, nullptr); }
CUresult cuLaunch(CUfunction f) { return cuLaunchGridAsync(f, 1, 1, nullptr); }

CUresult cuFuncGetAttribute(int* v, int attr, CUfunction f) {
    cudaFuncAttributes a;
    silly_kernel* k = f ? &f->k : nullptr;
    // cudaFuncGetAttributes looks kernels up by host stub; reuse its logic by registering this one.
    static std::map<CUfunction, bool> registered;
    if (k && !registered[f]) registered[f] = silly_register(k, f);
    cudaError_t e = cudaFuncGetAttributes(&a, f);
    if (e != cudaSuccess) return R(e);
    switch (attr) {
        case 0: *v = a.maxThreadsPerBlock; break;  // CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
        case 1: *v = (int)a.sharedSizeBytes; break;
        default: *v = 0;
    }
    return CUDA_SUCCESS;
}

CUresult cuOccupancyMaxPotentialBlockSize(int* minGrid, int* block, CUfunction f, CUoccupancyB2DSize, size_t,
                                          int limit) {
    int maxThreads = 0;
    CUresult e = cuFuncGetAttribute(&maxThreads, 0, f);
    if (e != CUDA_SUCCESS) return e;
    *block = limit && limit < maxThreads ? limit : maxThreads;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    *minGrid = sms * (2048 / *block > 0 ? 2048 / *block : 1);
    return CUDA_SUCCESS;
}

// ---- memory, streams, events ----

static void* P(CUdeviceptr p) { return (void*)(uintptr_t)p; }

CUresult cuMemAlloc(CUdeviceptr* p, size_t n) {
    void* q = nullptr;
    cudaError_t e = cudaMalloc(&q, n);
    *p = (CUdeviceptr)(uintptr_t)q;
    return R(e);
}
CUresult cuMemFree(CUdeviceptr p) { return R(cudaFree(P(p))); }
CUresult cuMemAllocHost(void** p, size_t n) { return R(cudaMallocHost(p, n)); }
CUresult cuMemFreeHost(void* p) { return R(cudaFreeHost(p)); }
CUresult cuMemcpyHtoD(CUdeviceptr d, const void* s, size_t n) { return R(cudaMemcpy(P(d), s, n, cudaMemcpyHostToDevice)); }
CUresult cuMemcpyDtoH(void* d, CUdeviceptr s, size_t n) { return R(cudaMemcpy(d, P(s), n, cudaMemcpyDeviceToHost)); }
CUresult cuMemcpyDtoD(CUdeviceptr d, CUdeviceptr s, size_t n) {
    return R(cudaMemcpy(P(d), P(s), n, cudaMemcpyDeviceToDevice));
}
CUresult cuMemcpyHtoDAsync(CUdeviceptr d, const void* s, size_t n, CUstream st) {
    return R(cudaMemcpyAsync(P(d), s, n, cudaMemcpyHostToDevice, st));
}
CUresult cuMemcpyDtoHAsync(void* d, CUdeviceptr s, size_t n, CUstream st) {
    return R(cudaMemcpyAsync(d, P(s), n, cudaMemcpyDeviceToHost, st));
}
CUresult cuMemsetD8(CUdeviceptr p, unsigned char v, size_t n) { return R(cudaMemset(P(p), v, n)); }
CUresult cuMemsetD32(CUdeviceptr p, unsigned v, size_t n) {
    cudaDeviceSynchronize();
    for (size_t i = 0; i < n; i++) ((unsigned*)P(p))[i] = v;
    return CUDA_SUCCESS;
}
CUresult cuMemGetInfo(size_t* f, size_t* t) { return R(cudaMemGetInfo(f, t)); }

CUresult cuStreamCreate(CUstream* s, unsigned flags) { return R(cudaStreamCreateWithFlags(s, flags)); }
CUresult cuStreamDestroy(CUstream s) { return R(cudaStreamDestroy(s)); }
CUresult cuStreamSynchronize(CUstream s) { return R(cudaStreamSynchronize(s)); }
CUresult cuEventCreate(CUevent* e, unsigned flags) { return R(cudaEventCreateWithFlags(e, flags)); }
CUresult cuEventRecord(CUevent e, CUstream s) { return R(cudaEventRecord(e, s)); }
CUresult cuEventSynchronize(CUevent e) { return R(cudaEventSynchronize(e)); }
CUresult cuEventElapsedTime(float* ms, CUevent a, CUevent b) { return R(cudaEventElapsedTime(ms, a, b)); }
CUresult cuEventDestroy(CUevent e) { return R(cudaEventDestroy(e)); }

// ---- arrays and textures: translate to the runtime's descriptors ----

static cudaChannelFormatDesc channelDesc(CUarray_format f, unsigned n) {
    int bits = (f & 0x0f) == 0x01 || (f & 0x0f) == 0x08 ? 8 : (f & 0x0f) == 0x02 || (f & 0x0f) == 0x09 ? 16 : 32;
    if (f == CU_AD_FORMAT_HALF) bits = 16;
    cudaChannelFormatKind kind = f >= CU_AD_FORMAT_HALF       ? cudaChannelFormatKindFloat
                                 : f >= CU_AD_FORMAT_SIGNED_INT8 ? cudaChannelFormatKindSigned
                                                                 : cudaChannelFormatKindUnsigned;
    return {bits, n > 1 ? bits : 0, n > 2 ? bits : 0, n > 3 ? bits : 0, kind};
}

CUresult cuArrayCreate(CUarray* a, const CUDA_ARRAY_DESCRIPTOR* d) {
    cudaChannelFormatDesc desc = channelDesc(d->Format, d->NumChannels);
    return R(cudaMallocArray(a, &desc, d->Width, d->Height));
}
CUresult cuArrayDestroy(CUarray a) { return R(cudaFreeArray(a)); }

static void* hostSide(CUmemorytype t, const void* host, CUdeviceptr dev) {
    return t == CU_MEMORYTYPE_HOST ? (void*)host : P(dev);  // unified: device memory is host-visible
}

CUresult cuMemcpy2D(const CUDA_MEMCPY2D* p) {
    bool srcArr = p->srcMemoryType == CU_MEMORYTYPE_ARRAY, dstArr = p->dstMemoryType == CU_MEMORYTYPE_ARRAY;
    if (srcArr && dstArr) return CUDA_ERROR_NOT_SUPPORTED;
    if (dstArr) {
        const char* src = (const char*)hostSide(p->srcMemoryType, p->srcHost, p->srcDevice) + p->srcY * p->srcPitch +
                          p->srcXInBytes;
        size_t pitch = p->srcPitch ? p->srcPitch : p->WidthInBytes;
        return R(cudaMemcpy2DToArray(p->dstArray, p->dstXInBytes, p->dstY, src, pitch, p->WidthInBytes, p->Height,
                                     cudaMemcpyDefault));
    }
    char* dst = (char*)hostSide(p->dstMemoryType, p->dstHost, p->dstDevice) + p->dstY * p->dstPitch + p->dstXInBytes;
    size_t dpitch = p->dstPitch ? p->dstPitch : p->WidthInBytes;
    if (srcArr)
        return R(cudaMemcpy2DFromArray(dst, dpitch, p->srcArray, p->srcXInBytes, p->srcY, p->WidthInBytes, p->Height,
                                       cudaMemcpyDefault));
    const char* src = (const char*)hostSide(p->srcMemoryType, p->srcHost, p->srcDevice) + p->srcY * p->srcPitch +
                      p->srcXInBytes;
    return R(cudaMemcpy2D(dst, dpitch, src, p->srcPitch ? p->srcPitch : p->WidthInBytes, p->WidthInBytes, p->Height,
                          cudaMemcpyDefault));
}

static bool resourceDesc(const CUDA_RESOURCE_DESC* in, cudaResourceDesc* out) {
    *out = {};
    switch (in->resType) {
        case CU_RESOURCE_TYPE_ARRAY:
            out->resType = cudaResourceTypeArray;
            out->res.array.array = in->res.array.hArray;
            return true;
        case CU_RESOURCE_TYPE_LINEAR:
            out->resType = cudaResourceTypeLinear;
            out->res.linear = {P(in->res.linear.devPtr), channelDesc(in->res.linear.format, in->res.linear.numChannels),
                               in->res.linear.sizeInBytes};
            return true;
        case CU_RESOURCE_TYPE_PITCH2D:
            out->resType = cudaResourceTypePitch2D;
            out->res.pitch2D = {P(in->res.pitch2D.devPtr),
                                channelDesc(in->res.pitch2D.format, in->res.pitch2D.numChannels),
                                in->res.pitch2D.width, in->res.pitch2D.height, in->res.pitch2D.pitchInBytes};
            return true;
        default:
            return false;
    }
}

CUresult cuTexObjectCreate(CUtexObject* t, const CUDA_RESOURCE_DESC* res, const CUDA_TEXTURE_DESC* tex, const void*) {
    cudaResourceDesc rd;
    if (!t || !res || !tex || !resourceDesc(res, &rd)) return CUDA_ERROR_INVALID_VALUE;
    cudaTextureDesc td = {};
    for (int i = 0; i < 3; i++) td.addressMode[i] = (cudaTextureAddressMode)tex->addressMode[i];
    td.filterMode = (cudaTextureFilterMode)tex->filterMode;
    td.normalizedCoords = (tex->flags & CU_TRSF_NORMALIZED_COORDINATES) != 0;
    // Integer formats read as normalized floats unless CU_TRSF_READ_AS_INTEGER.
    td.readMode = (tex->flags & CU_TRSF_READ_AS_INTEGER) ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    cudaTextureObject_t obj;
    cudaError_t e = cudaCreateTextureObject(&obj, &rd, &td, nullptr);
    *t = (CUtexObject)(uintptr_t)obj;
    return R(e);
}
CUresult cuTexObjectDestroy(CUtexObject t) { return R(cudaDestroyTextureObject((cudaTextureObject_t)(uintptr_t)t)); }
CUresult cuSurfObjectCreate(CUsurfObject* s, const CUDA_RESOURCE_DESC* res) {
    cudaResourceDesc rd;
    if (!s || !res || !resourceDesc(res, &rd)) return CUDA_ERROR_INVALID_VALUE;
    cudaSurfaceObject_t obj;
    cudaError_t e = cudaCreateSurfaceObject(&obj, &rd);
    *s = (CUsurfObject)(uintptr_t)obj;
    return R(e);
}
CUresult cuSurfObjectDestroy(CUsurfObject s) { return R(cudaDestroySurfaceObject((cudaSurfaceObject_t)(uintptr_t)s)); }

// ---- NVRTC ----

struct _nvrtcProgram {
    std::string src, name, module, log;
    Files headers;
};

const char* nvrtcGetErrorString(nvrtcResult r) {
    switch (r) {
        case NVRTC_SUCCESS: return "NVRTC_SUCCESS";
        case NVRTC_ERROR_COMPILATION: return "NVRTC_ERROR_COMPILATION";
        case NVRTC_ERROR_INVALID_INPUT: return "NVRTC_ERROR_INVALID_INPUT";
        case NVRTC_ERROR_INVALID_PROGRAM: return "NVRTC_ERROR_INVALID_PROGRAM";
        default: return "NVRTC_ERROR";
    }
}
nvrtcResult nvrtcVersion(int* major, int* minor) {
    *major = 12;
    *minor = 0;
    return NVRTC_SUCCESS;
}
nvrtcResult nvrtcCreateProgram(nvrtcProgram* p, const char* src, const char* name, int numHeaders,
                               const char* const* headers, const char* const* includeNames) {
    if (!p || !src) return NVRTC_ERROR_INVALID_INPUT;
    auto* prog = new _nvrtcProgram{src, name && *name ? name : "default_program"};
    for (int i = 0; i < numHeaders; i++) prog->headers.emplace_back(includeNames[i], headers[i]);
    *p = prog;
    return NVRTC_SUCCESS;
}
nvrtcResult nvrtcDestroyProgram(nvrtcProgram* p) {
    if (!p) return NVRTC_ERROR_INVALID_INPUT;
    delete *p;
    *p = nullptr;
    return NVRTC_SUCCESS;
}

// Options (--gpu-architecture & co.) don't apply to Metal and are ignored.
nvrtcResult nvrtcCompileProgram(nvrtcProgram p, int, const char* const*) {
    if (!p) return NVRTC_ERROR_INVALID_PROGRAM;
    std::string name = p->name.substr(p->name.find_last_of('/') + 1);
    if (name.size() < 3 || name.compare(name.size() - 3, 3, ".cu")) name += ".cu";
    p->module = translate("sillycc.py", "--module", p->src, name.c_str(), p->log, p->headers);
    return p->module.empty() ? NVRTC_ERROR_COMPILATION : NVRTC_SUCCESS;
}

static nvrtcResult moduleSize(nvrtcProgram p, size_t* n) {
    if (!p || p->module.empty()) return NVRTC_ERROR_INVALID_PROGRAM;
    *n = p->module.size() + 1;
    return NVRTC_SUCCESS;
}
static nvrtcResult moduleCopy(nvrtcProgram p, char* out) {
    if (!p || p->module.empty()) return NVRTC_ERROR_INVALID_PROGRAM;
    memcpy(out, p->module.c_str(), p->module.size() + 1);
    return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetPTXSize(nvrtcProgram p, size_t* n) { return moduleSize(p, n); }
nvrtcResult nvrtcGetPTX(nvrtcProgram p, char* out) { return moduleCopy(p, out); }
nvrtcResult nvrtcGetCUBINSize(nvrtcProgram p, size_t* n) { return moduleSize(p, n); }
nvrtcResult nvrtcGetCUBIN(nvrtcProgram p, char* out) { return moduleCopy(p, out); }
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram p, size_t* n) {
    if (!p) return NVRTC_ERROR_INVALID_PROGRAM;
    *n = p->log.size() + 1;
    return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetProgramLog(nvrtcProgram p, char* out) {
    if (!p) return NVRTC_ERROR_INVALID_PROGRAM;
    memcpy(out, p->log.c_str(), p->log.size() + 1);
    return NVRTC_SUCCESS;
}

// ---- virtual memory management: unsupported (the attribute says so) ----

CUresult cuMemGetAllocationGranularity(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) {
    return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult cuMemAddressReserve(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) {
    return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult cuMemAddressFree(CUdeviceptr, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemCreate(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) {
    return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult cuMemRelease(CUmemGenericAllocationHandle) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) {
    return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult cuMemUnmap(CUdeviceptr, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuDeviceCanAccessPeer(int* can, CUdevice a, CUdevice b) { return R(cudaDeviceCanAccessPeer(can, a, b)); }
CUresult cuCtxEnablePeerAccess(CUcontext, unsigned) { return CUDA_ERROR_NOT_SUPPORTED; }
