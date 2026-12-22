// sillyCUDA: CUDA/OpenGL interop on macOS's OpenGL. Resources are mirrored in
// unified memory: mapping copies GL -> CUDA (unless WriteDiscard), unmapping
// copies back (unless ReadOnly). The calling thread needs a current GL context.
#pragma once
#ifndef GL_SILENCE_DEPRECATION
#define GL_SILENCE_DEPRECATION
#endif
#include <OpenGL/gl.h>
#include "cuda_runtime.h"

cudaError_t cudaGraphicsGLRegisterBuffer(cudaGraphicsResource_t* r, GLuint buffer, unsigned flags);
cudaError_t cudaGraphicsGLRegisterImage(cudaGraphicsResource_t* r, GLuint image, GLenum target, unsigned flags);
enum cudaGLDeviceList { cudaGLDeviceListAll = 1, cudaGLDeviceListCurrentFrame = 2, cudaGLDeviceListNextFrame = 3 };
cudaError_t cudaGLGetDevices(unsigned* count, int* devices, unsigned maxDevices, cudaGLDeviceList list);
inline cudaError_t cudaGLSetGLDevice(int device) { return cudaSetDevice(device); }
