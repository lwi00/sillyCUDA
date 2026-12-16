// sillyCUDA: CUDA/OpenGL interop. Metal can't see OpenGL objects, so each
// registered resource gets a CUDA-side copy (unified memory or a cudaArray) and
// map/unmap copy between them on the calling thread's GL context.
// ponytail: a full copy per map/unmap; IOSurface-backed sharing if it ever matters.
#define GL_SILENCE_DEPRECATION
#include "cuda_gl_interop.h"
#include <OpenGL/OpenGL.h>
#include <OpenGL/glext.h>
#include <vector>

struct cudaGraphicsResource {
    GLuint name;
    GLenum target;  // 0 for buffers
    unsigned flags;
    bool mapped = false;
    void* buffer = nullptr;  // buffers
    size_t size = 0;
    cudaArray_t array = nullptr;  // images
    GLsizei w = 0, h = 0;
    GLenum format = 0, type = 0;
    size_t texel = 0;
};

namespace {

struct Binding {  // restores a GL binding on scope exit
    GLenum target;
    GLint prev;
    Binding(GLenum t, GLenum query, GLuint name) : target(t) {
        glGetIntegerv(query, &prev);
        if (t == GL_TEXTURE_2D || t == GL_TEXTURE_RECTANGLE_ARB) glBindTexture(t, name);
        else glBindBuffer(t, name);
    }
    ~Binding() {
        if (target == GL_TEXTURE_2D || target == GL_TEXTURE_RECTANGLE_ARB) glBindTexture(target, prev);
        else glBindBuffer(target, prev);
    }
};

struct Format {
    GLint internal;
    cudaChannelFormatDesc desc;
    GLenum format, type;
    size_t texel;
};
const Format kFormats[] = {
    {GL_RGBA8, {8, 8, 8, 8, cudaChannelFormatKindUnsigned}, GL_RGBA, GL_UNSIGNED_BYTE, 4},
    {GL_RGBA, {8, 8, 8, 8, cudaChannelFormatKindUnsigned}, GL_RGBA, GL_UNSIGNED_BYTE, 4},
    {GL_RGBA32F_ARB, {32, 32, 32, 32, cudaChannelFormatKindFloat}, GL_RGBA, GL_FLOAT, 16},
    {GL_RGBA16F_ARB, {16, 16, 16, 16, cudaChannelFormatKindFloat}, GL_RGBA, GL_HALF_FLOAT_ARB, 8},
    {GL_LUMINANCE32F_ARB, {32, 0, 0, 0, cudaChannelFormatKindFloat}, GL_LUMINANCE, GL_FLOAT, 4},
};

GLenum textureQuery(GLenum target) {
    return target == GL_TEXTURE_2D ? GL_TEXTURE_BINDING_2D : GL_TEXTURE_BINDING_RECTANGLE_ARB;
}

// Pixel transfers must not read from / write into a bound PBO, and rows are tight.
struct PlainPixelTransfer {
    GLint unpackBuf, packBuf, unpackAlign, packAlign;
    PlainPixelTransfer() {
        glGetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING_ARB, &unpackBuf);
        glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING_ARB, &packBuf);
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &unpackAlign);
        glGetIntegerv(GL_PACK_ALIGNMENT, &packAlign);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);
        glBindBuffer(GL_PIXEL_PACK_BUFFER_ARB, 0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
    }
    ~PlainPixelTransfer() {
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, unpackBuf);
        glBindBuffer(GL_PIXEL_PACK_BUFFER_ARB, packBuf);
        glPixelStorei(GL_UNPACK_ALIGNMENT, unpackAlign);
        glPixelStorei(GL_PACK_ALIGNMENT, packAlign);
    }
};

cudaError_t glFailed() {
    while (glGetError() != GL_NO_ERROR) {}
    return cudaErrorInvalidValue;
}

cudaError_t toCuda(cudaGraphicsResource* r) {  // GL -> CUDA copy, at map
    if (r->flags & cudaGraphicsMapFlagsWriteDiscard) return cudaSuccess;
    if (!r->target) {
        Binding b(GL_ARRAY_BUFFER, GL_ARRAY_BUFFER_BINDING, r->name);
        glGetBufferSubData(GL_ARRAY_BUFFER, 0, r->size, r->buffer);
        return glGetError() == GL_NO_ERROR ? cudaSuccess : glFailed();
    }
    std::vector<unsigned char> pixels(r->w * r->h * r->texel);
    {
        PlainPixelTransfer plain;
        Binding b(r->target, textureQuery(r->target), r->name);
        glGetTexImage(r->target, 0, r->format, r->type, pixels.data());
        if (glGetError() != GL_NO_ERROR) return glFailed();
    }
    size_t row = r->w * r->texel;
    return cudaMemcpy2DToArray(r->array, 0, 0, pixels.data(), row, row, r->h, cudaMemcpyHostToDevice);
}

cudaError_t toGL(cudaGraphicsResource* r) {  // CUDA -> GL copy, at unmap
    if (r->flags & cudaGraphicsMapFlagsReadOnly) return cudaSuccess;
    if (!r->target) {
        Binding b(GL_ARRAY_BUFFER, GL_ARRAY_BUFFER_BINDING, r->name);
        glBufferSubData(GL_ARRAY_BUFFER, 0, r->size, r->buffer);
        return glGetError() == GL_NO_ERROR ? cudaSuccess : glFailed();
    }
    size_t row = r->w * r->texel;
    std::vector<unsigned char> pixels(row * r->h);
    cudaError_t e = cudaMemcpy2DFromArray(pixels.data(), row, r->array, 0, 0, row, r->h, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return e;
    PlainPixelTransfer plain;
    Binding b(r->target, textureQuery(r->target), r->name);
    glTexSubImage2D(r->target, 0, 0, 0, r->w, r->h, r->format, r->type, pixels.data());
    return glGetError() == GL_NO_ERROR ? cudaSuccess : glFailed();
}

}  // namespace

cudaError_t cudaGraphicsGLRegisterBuffer(cudaGraphicsResource_t* out, GLuint buffer, unsigned flags) {
    if (!out) return cudaErrorInvalidValue;
    if (!CGLGetCurrentContext()) return cudaErrorInvalidGraphicsContext;
    GLint size = 0;
    {
        Binding b(GL_ARRAY_BUFFER, GL_ARRAY_BUFFER_BINDING, buffer);
        glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &size);
    }
    if (glGetError() != GL_NO_ERROR || size <= 0) return glFailed();
    auto* r = new cudaGraphicsResource{buffer, 0, flags};
    r->size = size;
    if (cudaError_t e = cudaMalloc(&r->buffer, r->size)) {
        delete r;
        return e;
    }
    *out = r;
    return cudaSuccess;
}

cudaError_t cudaGraphicsGLRegisterImage(cudaGraphicsResource_t* out, GLuint image, GLenum target, unsigned flags) {
    if (!out) return cudaErrorInvalidValue;
    if (!CGLGetCurrentContext()) return cudaErrorInvalidGraphicsContext;
    if (target != GL_TEXTURE_2D && target != GL_TEXTURE_RECTANGLE_ARB) return cudaErrorNotSupported;
    GLint w = 0, h = 0, internal = 0;
    {
        Binding b(target, textureQuery(target), image);
        glGetTexLevelParameteriv(target, 0, GL_TEXTURE_WIDTH, &w);
        glGetTexLevelParameteriv(target, 0, GL_TEXTURE_HEIGHT, &h);
        glGetTexLevelParameteriv(target, 0, GL_TEXTURE_INTERNAL_FORMAT, &internal);
    }
    if (glGetError() != GL_NO_ERROR || w <= 0 || h <= 0) return glFailed();
    const Format* f = nullptr;
    for (const Format& k : kFormats)
        if (k.internal == internal) f = &k;
    if (!f) {
        fprintf(stderr, "sillyCUDA: GL interop: unsupported texture format 0x%x\n", internal);
        return cudaErrorNotSupported;
    }
    auto* r = new cudaGraphicsResource{image, target, flags};
    r->w = w;
    r->h = h;
    r->format = f->format;
    r->type = f->type;
    r->texel = f->texel;
    if (cudaError_t e = cudaMallocArray(&r->array, &f->desc, w, h, cudaArraySurfaceLoadStore)) {
        delete r;
        return e;
    }
    *out = r;
    return cudaSuccess;
}

cudaError_t cudaGraphicsMapResources(int count, cudaGraphicsResource_t* rs, cudaStream_t s) {
    if (count < 0 || (count && !rs)) return cudaErrorInvalidValue;
    for (int i = 0; i < count; i++)
        if (!rs[i]) return cudaErrorInvalidResourceHandle;
        else if (rs[i]->mapped) return cudaErrorAlreadyMapped;
    if (cudaError_t e = cudaStreamSynchronize(s)) return e;  // GL's view is current; CUDA work after this sees it
    for (int i = 0; i < count; i++) {
        if (cudaError_t e = toCuda(rs[i])) return e;
        rs[i]->mapped = true;
    }
    return cudaSuccess;
}

cudaError_t cudaGraphicsUnmapResources(int count, cudaGraphicsResource_t* rs, cudaStream_t s) {
    if (count < 0 || (count && !rs)) return cudaErrorInvalidValue;
    for (int i = 0; i < count; i++)
        if (!rs[i]) return cudaErrorInvalidResourceHandle;
        else if (!rs[i]->mapped) return cudaErrorNotMapped;
    if (cudaError_t e = cudaStreamSynchronize(s)) return e;  // CUDA writes done before GL reads them
    for (int i = 0; i < count; i++) {
        rs[i]->mapped = false;
        if (cudaError_t e = toGL(rs[i])) return e;
    }
    return cudaSuccess;
}

cudaError_t cudaGraphicsResourceGetMappedPointer(void** p, size_t* size, cudaGraphicsResource_t r) {
    if (!r || !p) return cudaErrorInvalidValue;
    if (!r->mapped) return cudaErrorNotMapped;
    if (r->target) return cudaErrorInvalidValue;  // images map to arrays
    *p = r->buffer;
    if (size) *size = r->size;
    return cudaSuccess;
}

cudaError_t cudaGraphicsSubResourceGetMappedArray(cudaArray_t* a, cudaGraphicsResource_t r, unsigned index,
                                                  unsigned level) {
    if (!r || !a || !r->target || index || level) return cudaErrorInvalidValue;
    if (!r->mapped) return cudaErrorNotMapped;
    *a = r->array;
    return cudaSuccess;
}

cudaError_t cudaGraphicsResourceSetMapFlags(cudaGraphicsResource_t r, unsigned flags) {
    if (!r) return cudaErrorInvalidResourceHandle;
    r->flags = flags;
    return cudaSuccess;
}

cudaError_t cudaGraphicsUnregisterResource(cudaGraphicsResource_t r) {
    if (!r) return cudaErrorInvalidResourceHandle;
    if (r->buffer) cudaFree(r->buffer);
    if (r->array) cudaFreeArray(r->array);
    delete r;
    return cudaSuccess;
}

cudaError_t cudaGLGetDevices(unsigned* count, int* devices, unsigned maxDevices, cudaGLDeviceList) {
    if (!count) return cudaErrorInvalidValue;
    *count = 1;
    if (devices && maxDevices) devices[0] = 0;
    return cudaSuccess;
}
