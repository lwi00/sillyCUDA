// Device code that cannot compile: sillynvcc must fail at build time, like nvcc.
__global__ void broken(float* out) {
    out[threadIdx.x] = undefined_variable;
}

int main() { return 0; }
