// Kernels for driver_api.cpp, built into a module (`sillynvcc -fatbin`).
template <int N>
__device__ float tileSum(const float* x) {  // __shared__ state inside a templated helper
    __shared__ float tile[N];
    tile[threadIdx.x] = x[blockIdx.x * N + threadIdx.x];
    __syncthreads();
    for (int s = N / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) tile[threadIdx.x] += tile[threadIdx.x + s];
        __syncthreads();
    }
    return tile[0];
}

extern "C" __global__ void scale(float* y, const float* x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i];
}

extern "C" __global__ void sums(float* out, const float* x, char tag, float4 unused, size_t stride) {
    float s = tileSum<64>(x);
    if (threadIdx.x == 0) out[blockIdx.x * stride] = s + tag;
}
