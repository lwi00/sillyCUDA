// sillyCUDA: the rest of libcuda's exported ABI, so a sillyCUDA libcuda.dylib can
// stand in for NVIDIA's where programs dlopen the driver (cuda_drvapi_dynlink).
// _v2 names are the entry points libcuda really exports (cuda.h renames to them);
// cuCtxCreate_v2 has the pre-CUDA-13 signature. Entry points sillyCUDA doesn't
// implement (texture references, D3D, IPC, ...) exist and say so when called.
#include "cuda.h"
#include <cstdio>

extern "C" {
CUresult cuArrayCreate_v2(CUarray* a, const CUDA_ARRAY_DESCRIPTOR* d) { return cuArrayCreate(a, d); }
CUresult cuCtxCreate_v2(CUcontext* c, unsigned flags, CUdevice d) { return cuCtxCreate(c, nullptr, flags, d); }
CUresult cuCtxDestroy_v2(CUcontext c) { return cuCtxDestroy(c); }
CUresult cuCtxPopCurrent_v2(CUcontext* c) { return cuCtxPopCurrent(c); }
CUresult cuCtxPushCurrent_v2(CUcontext c) { return cuCtxPushCurrent(c); }
CUresult cuDeviceTotalMem_v2(size_t* bytes, CUdevice d) { return cuDeviceTotalMem(bytes, d); }
CUresult cuEventDestroy_v2(CUevent e) { return cuEventDestroy(e); }
CUresult cuMemAllocHost_v2(void** p, size_t n) { return cuMemAllocHost(p, n); }
CUresult cuMemAlloc_v2(CUdeviceptr* p, size_t n) { return cuMemAlloc(p, n); }
CUresult cuMemFree_v2(CUdeviceptr p) { return cuMemFree(p); }
CUresult cuMemGetInfo_v2(size_t* f, size_t* t) { return cuMemGetInfo(f, t); }
CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D* p) { return cuMemcpy2D(p); }
CUresult cuMemcpyDtoD_v2(CUdeviceptr d, CUdeviceptr s, size_t n) { return cuMemcpyDtoD(d, s, n); }
CUresult cuMemcpyDtoHAsync_v2(void* d, CUdeviceptr s, size_t n, CUstream st) { return cuMemcpyDtoHAsync(d, s, n, st); }
CUresult cuMemcpyDtoH_v2(void* d, CUdeviceptr s, size_t n) { return cuMemcpyDtoH(d, s, n); }
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr d, const void* s, size_t n, CUstream st) { return cuMemcpyHtoDAsync(d, s, n, st); }
CUresult cuMemcpyHtoD_v2(CUdeviceptr d, const void* s, size_t n) { return cuMemcpyHtoD(d, s, n); }
CUresult cuMemsetD32_v2(CUdeviceptr p, unsigned v, size_t n) { return cuMemsetD32(p, v, n); }
CUresult cuMemsetD8_v2(CUdeviceptr p, unsigned char v, size_t n) { return cuMemsetD8(p, v, n); }
CUresult cuStreamDestroy_v2(CUstream s) { return cuStreamDestroy(s); }

CUresult cuCtxAttach(CUcontext* c, unsigned) { return cuCtxGetCurrent(c); }
CUresult cuCtxDetach(CUcontext) { return CUDA_SUCCESS; }
CUresult cuCtxGetApiVersion(CUcontext, unsigned* v) { *v = 3020; return CUDA_SUCCESS; }
CUresult cuCtxGetDevice(CUdevice* d) { *d = 0; return CUDA_SUCCESS; }
CUresult cuEventQuery(CUevent e) { return (CUresult)cudaEventQuery(e); }
CUresult cuMemcpy(CUdeviceptr d, CUdeviceptr s, size_t n) { return (CUresult)cudaMemcpy((void*)d, (const void*)s, n, cudaMemcpyDefault); }
CUresult cuProfilerStop() { return CUDA_SUCCESS; }
CUresult cuStreamQuery(CUstream s) { return (CUresult)cudaStreamQuery(s); }
CUresult cuStreamWaitEvent(CUstream s, CUevent e, unsigned flags) { return (CUresult)cudaStreamWaitEvent(s, e, flags); }

static CUresult unsupported(const char* name) {
    fprintf(stderr, "sillyCUDA: %s is not supported\n", name);
    return CUDA_ERROR_NOT_SUPPORTED;
}
#define UNSUPPORTED(name) CUresult name(...) { return unsupported(#name); }
UNSUPPORTED(cuArray3DCreate) UNSUPPORTED(cuArray3DCreate_v2) UNSUPPORTED(cuArray3DGetDescriptor)
UNSUPPORTED(cuArray3DGetDescriptor_v2) UNSUPPORTED(cuArrayGetDescriptor) UNSUPPORTED(cuArrayGetDescriptor_v2)
UNSUPPORTED(cuCtxGetCacheConfig) UNSUPPORTED(cuCtxGetLimit) UNSUPPORTED(cuCtxGetSharedMemConfig)
UNSUPPORTED(cuCtxSetCacheConfig) UNSUPPORTED(cuCtxSetLimit) UNSUPPORTED(cuCtxSetSharedMemConfig)
UNSUPPORTED(cuD3D10CtxCreate) UNSUPPORTED(cuD3D10GetDevice) UNSUPPORTED(cuD3D11CtxCreate)
UNSUPPORTED(cuD3D11GetDevice) UNSUPPORTED(cuD3D9CtxCreate) UNSUPPORTED(cuD3D9GetDevice)
UNSUPPORTED(cuDeviceGetByPCIBusId) UNSUPPORTED(cuDeviceGetPCIBusId) UNSUPPORTED(cuDeviceGetProperties)
UNSUPPORTED(cuFuncSetCacheConfig) UNSUPPORTED(cuFuncSetSharedMemConfig) UNSUPPORTED(cuGLCtxCreate)
UNSUPPORTED(cuGetExportTable) UNSUPPORTED(cuGraphicsD3D10RegisterResource) UNSUPPORTED(cuGraphicsD3D11RegisterResource)
UNSUPPORTED(cuGraphicsD3D9RegisterResource) UNSUPPORTED(cuGraphicsGLRegisterBuffer) UNSUPPORTED(cuGraphicsGLRegisterImage)
UNSUPPORTED(cuGraphicsMapResources) UNSUPPORTED(cuGraphicsResourceGetMappedPointer) UNSUPPORTED(cuGraphicsResourceGetMappedPointer_v2)
UNSUPPORTED(cuGraphicsResourceSetMapFlags) UNSUPPORTED(cuGraphicsSubResourceGetMappedArray) UNSUPPORTED(cuGraphicsUnmapResources)
UNSUPPORTED(cuGraphicsUnregisterResource) UNSUPPORTED(cuIpcCloseMemHandle) UNSUPPORTED(cuIpcGetEventHandle)
UNSUPPORTED(cuIpcGetMemHandle) UNSUPPORTED(cuIpcOpenEventHandle) UNSUPPORTED(cuIpcOpenMemHandle)
UNSUPPORTED(cuMemAllocPitch) UNSUPPORTED(cuMemAllocPitch_v2) UNSUPPORTED(cuMemGetAddressRange)
UNSUPPORTED(cuMemGetAddressRange_v2) UNSUPPORTED(cuMemHostAlloc) UNSUPPORTED(cuMemHostGetDevicePointer)
UNSUPPORTED(cuMemHostGetDevicePointer_v2) UNSUPPORTED(cuMemHostGetFlags) UNSUPPORTED(cuMemHostRegister)
UNSUPPORTED(cuMemHostUnregister) UNSUPPORTED(cuMemcpy2DAsync) UNSUPPORTED(cuMemcpy2DAsync_v2)
UNSUPPORTED(cuMemcpy2DUnaligned) UNSUPPORTED(cuMemcpy2DUnaligned_v2) UNSUPPORTED(cuMemcpy3D)
UNSUPPORTED(cuMemcpy3DAsync) UNSUPPORTED(cuMemcpy3DAsync_v2) UNSUPPORTED(cuMemcpy3D_v2)
UNSUPPORTED(cuMemcpyAtoA) UNSUPPORTED(cuMemcpyAtoA_v2) UNSUPPORTED(cuMemcpyAtoD)
UNSUPPORTED(cuMemcpyAtoD_v2) UNSUPPORTED(cuMemcpyAtoH) UNSUPPORTED(cuMemcpyAtoHAsync)
UNSUPPORTED(cuMemcpyAtoHAsync_v2) UNSUPPORTED(cuMemcpyAtoH_v2) UNSUPPORTED(cuMemcpyDtoA)
UNSUPPORTED(cuMemcpyDtoA_v2) UNSUPPORTED(cuMemcpyDtoDAsync) UNSUPPORTED(cuMemcpyHtoA)
UNSUPPORTED(cuMemcpyHtoAAsync) UNSUPPORTED(cuMemcpyHtoAAsync_v2) UNSUPPORTED(cuMemcpyHtoA_v2)
UNSUPPORTED(cuMemcpyPeer) UNSUPPORTED(cuMemsetD16) UNSUPPORTED(cuMemsetD16_v2)
UNSUPPORTED(cuMemsetD2D16) UNSUPPORTED(cuMemsetD2D16_v2) UNSUPPORTED(cuMemsetD2D32)
UNSUPPORTED(cuMemsetD2D32_v2) UNSUPPORTED(cuMemsetD2D8) UNSUPPORTED(cuMemsetD2D8_v2)
UNSUPPORTED(cuMipmappedArrayCreate) UNSUPPORTED(cuMipmappedArrayDestroy) UNSUPPORTED(cuMipmappedArrayGetLevel)
UNSUPPORTED(cuModuleGetGlobal) UNSUPPORTED(cuModuleGetGlobal_v2) UNSUPPORTED(cuModuleGetSurfRef)
UNSUPPORTED(cuModuleGetTexRef) UNSUPPORTED(cuModuleLoadFatBinary) UNSUPPORTED(cuParamSetTexRef)
UNSUPPORTED(cuStreamAddCallback) UNSUPPORTED(cuSurfRefGetArray) UNSUPPORTED(cuSurfRefSetArray)
UNSUPPORTED(cuTexRefCreate) UNSUPPORTED(cuTexRefDestroy) UNSUPPORTED(cuTexRefGetAddress)
UNSUPPORTED(cuTexRefGetAddressMode) UNSUPPORTED(cuTexRefGetAddress_v2) UNSUPPORTED(cuTexRefGetArray)
UNSUPPORTED(cuTexRefGetFilterMode) UNSUPPORTED(cuTexRefGetFlags) UNSUPPORTED(cuTexRefGetFormat)
UNSUPPORTED(cuTexRefSetAddress) UNSUPPORTED(cuTexRefSetAddress2D) UNSUPPORTED(cuTexRefSetAddress2D_v2)
UNSUPPORTED(cuTexRefSetAddress2D_v3) UNSUPPORTED(cuTexRefSetAddressMode) UNSUPPORTED(cuTexRefSetAddress_v2)
UNSUPPORTED(cuTexRefSetArray) UNSUPPORTED(cuTexRefSetFilterMode) UNSUPPORTED(cuTexRefSetFlags)
UNSUPPORTED(cuTexRefSetFormat) UNSUPPORTED(cuWGLGetDevice)
}
