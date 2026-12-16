// CUDA/OpenGL interop on an offscreen CGL context: a buffer read and written
// by a kernel, a texture written through a surface, and a texture read back.
#define GL_SILENCE_DEPRECATION  // OpenGL is deprecated on macOS but still works
#include <cstdio>
#include <OpenGL/OpenGL.h>
#include "cuda_gl_interop.h"

#define CHECK(x) do { cudaError_t e_ = (x); if (e_) { printf("FAIL %s: %s\n", #x, cudaGetErrorName(e_)); return 1; } } while (0)

__global__ void twice(int* v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = 2 * v[i] + 1;
}

__global__ void paint(cudaSurfaceObject_t s, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) surf2Dwrite(make_uchar4(x, y, x ^ y, 255), s, x * 4, y);
}

__global__ void sum(cudaTextureObject_t t, int* out, int w, int h) {
    int x = threadIdx.x, y = threadIdx.y;
    if (x < w && y < h) atomicAdd(out, tex2D<uchar4>(t, x + 0.5f, y + 0.5f).z);
}

int main() {
    CGLPixelFormatAttribute attrs[] = {kCGLPFAAllowOfflineRenderers, (CGLPixelFormatAttribute)0};
    CGLPixelFormatObj pf;
    GLint npf;
    CGLContextObj ctx;
    if (CGLChoosePixelFormat(attrs, &pf, &npf) || !pf || CGLCreateContext(pf, nullptr, &ctx) || CGLSetCurrentContext(ctx))
        return printf("FAIL: no OpenGL context\n"), 1;

    cudaGraphicsResource_t r;
    unsigned none = 0;
    if (cudaGraphicsGLRegisterBuffer(&r, 12345, none) == cudaSuccess) return printf("FAIL: bogus buffer registered\n"), 1;

    // Buffer: GL data -> kernel -> GL.
    const int n = 1000;
    int host[n];
    for (int i = 0; i < n; i++) host[i] = i;
    GLuint buf;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, sizeof host, host, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    CHECK(cudaGraphicsGLRegisterBuffer(&r, buf, cudaGraphicsMapFlagsNone));
    int* d;
    size_t size;
    if (cudaGraphicsResourceGetMappedPointer((void**)&d, &size, r) != cudaErrorNotMapped) return printf("FAIL: unmapped pointer\n"), 1;
    CHECK(cudaGraphicsMapResources(1, &r));
    CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d, &size, r));
    if (size != sizeof host) return printf("FAIL: size %zu\n", size), 1;
    twice<<<(n + 255) / 256, 256>>>(d, n);
    CHECK(cudaGraphicsUnmapResources(1, &r));
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof host, host);
    for (int i = 0; i < n; i++)
        if (host[i] != 2 * i + 1) return printf("FAIL: buffer[%d] = %d\n", i, host[i]), 1;
    CHECK(cudaGraphicsUnregisterResource(r));

    // Texture: written by a kernel (WriteDiscard), then read by one (ReadOnly).
    const int w = 37, h = 21;
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    CHECK(cudaGraphicsGLRegisterImage(&r, tex, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard));
    CHECK(cudaGraphicsMapResources(1, &r));
    cudaArray_t arr;
    CHECK(cudaGraphicsSubResourceGetMappedArray(&arr, r, 0, 0));
    cudaResourceDesc rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaSurfaceObject_t surf;
    CHECK(cudaCreateSurfaceObject(&surf, &rd));
    paint<<<dim3(3, 2), dim3(16, 16)>>>(surf, w, h);
    CHECK(cudaDestroySurfaceObject(surf));
    CHECK(cudaGraphicsUnmapResources(1, &r));
    static unsigned char px[w * h * 4];
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    int want = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const unsigned char* p = px + 4 * (y * w + x);
            if (p[0] != x || p[1] != y || p[2] != (x ^ y) || p[3] != 255)
                return printf("FAIL: texel (%d,%d) = %d %d %d %d\n", x, y, p[0], p[1], p[2], p[3]), 1;
            want += x ^ y;
        }
    CHECK(cudaGraphicsResourceSetMapFlags(r, cudaGraphicsMapFlagsReadOnly));
    CHECK(cudaGraphicsMapResources(1, &r));
    CHECK(cudaGraphicsSubResourceGetMappedArray(&arr, r, 0, 0));
    cudaTextureDesc td = {};
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    cudaTextureObject_t t;
    CHECK(cudaCreateTextureObject(&t, &rd, &td, nullptr));
    int* total;
    CHECK(cudaMallocManaged(&total, sizeof(int)));
    *total = 0;
    sum<<<1, dim3(w, h)>>>(t, total, w, h);
    CHECK(cudaGraphicsUnmapResources(1, &r));
    if (*total != want) return printf("FAIL: texture sum %d, want %d\n", *total, want), 1;
    CHECK(cudaDestroyTextureObject(t));
    CHECK(cudaGraphicsUnregisterResource(r));
    printf("PASS\n");
    return 0;
}
