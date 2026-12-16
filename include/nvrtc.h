// sillyCUDA: NVRTC on Metal. "Compiling" runs the sillycc translator on the
// source; the resulting "PTX"/"CUBIN" is a module cuModuleLoadData accepts.
#pragma once
#include <cstddef>

#ifdef __cplusplus
extern "C" {  // C ABI, like CUDA's, so C code links too
#endif

enum nvrtcResult {
    NVRTC_SUCCESS = 0,
    NVRTC_ERROR_OUT_OF_MEMORY = 1,
    NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2,
    NVRTC_ERROR_INVALID_INPUT = 3,
    NVRTC_ERROR_INVALID_PROGRAM = 4,
    NVRTC_ERROR_INVALID_OPTION = 5,
    NVRTC_ERROR_COMPILATION = 6,
    NVRTC_ERROR_INTERNAL_ERROR = 11,
};
typedef struct _nvrtcProgram* nvrtcProgram;

const char* nvrtcGetErrorString(nvrtcResult r);
nvrtcResult nvrtcVersion(int* major, int* minor);
nvrtcResult nvrtcCreateProgram(nvrtcProgram* p, const char* src, const char* name, int numHeaders,
                               const char* const* headers, const char* const* includeNames);
nvrtcResult nvrtcDestroyProgram(nvrtcProgram* p);
nvrtcResult nvrtcCompileProgram(nvrtcProgram p, int numOptions, const char* const* options);
nvrtcResult nvrtcGetPTXSize(nvrtcProgram p, size_t* size);
nvrtcResult nvrtcGetPTX(nvrtcProgram p, char* ptx);
nvrtcResult nvrtcGetCUBINSize(nvrtcProgram p, size_t* size);
nvrtcResult nvrtcGetCUBIN(nvrtcProgram p, char* cubin);
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram p, size_t* size);
nvrtcResult nvrtcGetProgramLog(nvrtcProgram p, char* log);

#ifdef __cplusplus
}
#endif
