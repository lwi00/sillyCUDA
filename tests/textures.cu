// Texture paths NVIDIA's samples don't cover: unnormalized coordinates, point
// filtering, pitched and linear memory, uchar4 read as normalized float,
// integer surfaces, array round trips, and launching through cudaLaunchKernel.
#include <cuda.h>
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void fetch2D(float* out, int w, int h, cudaTextureObject_t tex) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) out[y * w + x] = tex2D<float>(tex, x + 0.5f, y + 0.5f);  // texel centers, unnormalized
}

__global__ void fetchLinear(int* out, int n, cudaTextureObject_t tex) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tex1Dfetch<int>(tex, i) * 2;
}

// Driver-API handles are integer typedefs; a plain unsigned long long stays a value.
__global__ void fetchLinearDrv(int* out, int n, CUtexObject tex, unsigned long long tag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tex1Dfetch<int>(tex, i) * 2 + (int)tag;
}
__global__ void readUnorm(float4* out, int w, cudaTextureObject_t tex) {
    int x = threadIdx.x;
    if (x < w) out[x] = tex2D<float4>(tex, x + 0.5f, 0.5f);
}

__global__ void surfaceInc(int w, int h, cudaSurfaceObject_t surf) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) {
        int v = surf2Dread<int>(surf, x * 4, y);
        surf2Dwrite(v + x * y, surf, x * (int)sizeof(int), y);
    }
}

static int bad = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        printf("FAILED: %s\n", what);
        bad++;
    }
}

int main() {
    const int w = 37, h = 19;  // odd sizes catch row-pitch mistakes
    std::vector<float> img(w * h), out(w * h);
    for (int i = 0; i < w * h; i++) img[i] = i * 0.25f;
    float* dout;
    cudaMalloc(&dout, w * h * sizeof(float));

    cudaTextureDesc td = {};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaChannelFormatDesc fdesc = cudaCreateChannelDesc<float>();
    dim3 block(8, 8), grid((w + 7) / 8, (h + 7) / 8);

    // 1. cudaArray, unnormalized point sampling, filled with cudaMemcpy2DToArray from a padded host image.
    cudaArray_t arr;
    cudaMallocArray(&arr, &fdesc, w, h);
    std::vector<float> padded(64 * h, -1.f);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) padded[y * 64 + x] = img[y * w + x];
    cudaMemcpy2DToArray(arr, 0, 0, padded.data(), 64 * sizeof(float), w * sizeof(float), h, cudaMemcpyHostToDevice);
    cudaResourceDesc rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaTextureObject_t tex;
    cudaCreateTextureObject(&tex, &rd, &td, nullptr);
    fetch2D<<<grid, block>>>(dout, w, h, tex);
    cudaMemcpy(out.data(), dout, w * h * sizeof(float), cudaMemcpyDeviceToHost);
    check(out == img, "array texture, unnormalized point sampling");

    // Array round trip: read back with cudaMemcpyFromArray starting mid-row.
    std::vector<float> back(w * h - 5);
    cudaMemcpyFromArray(back.data(), arr, 5 * sizeof(float), 0, back.size() * sizeof(float), cudaMemcpyDeviceToHost);
    check(std::equal(back.begin(), back.end(), img.begin() + 5), "cudaMemcpyFromArray");

    // 2. Pitched device memory as a texture, launched through cudaLaunchKernel.
    float* pitched;
    size_t pitch;
    cudaMallocPitch(&pitched, &pitch, w * sizeof(float), h);
    cudaMemcpy2D(pitched, pitch, img.data(), w * sizeof(float), w * sizeof(float), h, cudaMemcpyHostToDevice);
    rd = {};
    rd.resType = cudaResourceTypePitch2D;
    rd.res.pitch2D = {pitched, fdesc, (size_t)w, (size_t)h, pitch};
    cudaTextureObject_t ptex;
    check(cudaCreateTextureObject(&ptex, &rd, &td, nullptr) == cudaSuccess, "pitch2D texture creation");
    cudaMemset(dout, 0, w * h * sizeof(float));
    int wi = w, hi = h;
    void* args[] = {&dout, &wi, &hi, &ptex};
    check(cudaLaunchKernel((void*)fetch2D, grid, block, args, 0, 0) == cudaSuccess, "cudaLaunchKernel");
    cudaMemcpy(out.data(), dout, w * h * sizeof(float), cudaMemcpyDeviceToHost);
    check(out == img, "pitch2D texture via cudaLaunchKernel");

    // 3. Linear memory with tex1Dfetch.
    const int n = 1000;
    std::vector<int> ints(n), iout(n);
    for (int i = 0; i < n; i++) ints[i] = i * 3 - 500;
    int *din, *diout;
    cudaMalloc(&din, n * sizeof(int));
    cudaMalloc(&diout, n * sizeof(int));
    cudaMemcpy(din, ints.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    rd = {};
    rd.resType = cudaResourceTypeLinear;
    rd.res.linear = {din, cudaCreateChannelDesc<int>(), n * sizeof(int)};
    cudaTextureObject_t ltex;
    cudaCreateTextureObject(&ltex, &rd, &td, nullptr);
    fetchLinear<<<(n + 255) / 256, 256>>>(diout, n, ltex);
    cudaMemcpy(iout.data(), diout, n * sizeof(int), cudaMemcpyDeviceToHost);
    bool linOk = true;
    for (int i = 0; i < n; i++) linOk &= iout[i] == ints[i] * 2;
    check(linOk, "tex1Dfetch on linear memory");
    CUtexObject dtex = (CUtexObject)(uintptr_t)ltex;  // what cuTexObjectCreate hands out
    unsigned long long tag = 7;
    for (int how = 0; how < 2; how++) {
        cudaMemset(diout, 0, n * sizeof(int));
        if (how == 0) {
            fetchLinearDrv<<<(n + 255) / 256, 256>>>(diout, n, dtex, tag);
        } else {
            int nn = n;
            void* args[] = {&diout, &nn, &dtex, &tag};
            cudaLaunchKernel((void*)fetchLinearDrv, dim3((n + 255) / 256), dim3(256), args, 0, nullptr);
        }
        cudaMemcpy(iout.data(), diout, n * sizeof(int), cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int i = 0; i < n; i++) ok &= iout[i] == ints[i] * 2 + 7;
        check(ok, how ? "CUtexObject kernel param via cudaLaunchKernel" : "CUtexObject kernel param via a chevron launch");
    }

    // 4. uchar4 array read as normalized floats.
    const int uw = 16;
    unsigned char texels[uw * 4];
    for (int i = 0; i < uw * 4; i++) texels[i] = (unsigned char)(i * 4);
    cudaChannelFormatDesc u4 = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaArray_t uarr;
    cudaMallocArray(&uarr, &u4, uw, 1);
    cudaMemcpyToArray(uarr, 0, 0, texels, sizeof texels, cudaMemcpyHostToDevice);
    rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = uarr;
    td.readMode = cudaReadModeNormalizedFloat;
    cudaTextureObject_t utex;
    cudaCreateTextureObject(&utex, &rd, &td, nullptr);
    float* df4;
    cudaMalloc(&df4, uw * 4 * sizeof(float));
    readUnorm<<<1, uw>>>((float4*)df4, uw, utex);
    float f4[uw * 4];
    cudaMemcpy(f4, df4, sizeof f4, cudaMemcpyDeviceToHost);
    bool unormOk = true;
    for (int i = 0; i < uw * 4; i++) unormOk &= std::fabs(f4[i] - texels[i] / 255.f) < 1e-6f;
    check(unormOk, "uchar4 read as normalized float");

    // 5. Integer surface: read-modify-write in place, read back from the array.
    cudaChannelFormatDesc idesc = cudaCreateChannelDesc<int>();
    cudaArray_t sarr;
    cudaMallocArray(&sarr, &idesc, w, h, cudaArraySurfaceLoadStore);
    std::vector<int> sv(w * h, 7), sout(w * h);
    cudaMemcpyToArray(sarr, 0, 0, sv.data(), w * h * sizeof(int), cudaMemcpyHostToDevice);
    rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = sarr;
    cudaSurfaceObject_t surf;
    cudaCreateSurfaceObject(&surf, &rd);
    surfaceInc<<<grid, block>>>(w, h, surf);
    surfaceInc<<<grid, block>>>(w, h, surf);
    cudaMemcpyFromArray(sout.data(), sarr, 0, 0, w * h * sizeof(int), cudaMemcpyDeviceToHost);
    bool surfOk = true;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) surfOk &= sout[y * w + x] == 7 + 2 * x * y;
    check(surfOk, "int surface read/write");

    check(cudaGetLastError() == cudaSuccess, "no CUDA errors");
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad != 0;
}
