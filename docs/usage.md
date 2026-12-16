# Using sillyCUDA

## Requirements

- macOS 13+ on Apple Silicon (M1 or later)
- Xcode Command Line Tools with the Metal toolchain (`xcrun metal` must work)
- CMake 3.20+ and Python 3

If `xcrun metal` reports a missing Metal Toolchain (common right after an Xcode update), run:

```bash
xcodebuild -downloadComponent MetalToolchain
```

## Building sillyCUDA

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

## Compiling CUDA programs with `sillynvcc`

`tools/sillynvcc` works like `nvcc`:

```bash
tools/sillynvcc vectorAdd.cu -o vectorAdd          # build
tools/sillynvcc vectorAdd.cu -o vectorAdd -run     # build and run
tools/sillynvcc -c kernels.cu -o kernels.o         # compile only
tools/sillynvcc a.cu b.cpp -I inc -O2 -o app       # mixed sources
```

- `.cu` files are translated by `tools/sillycc.py`. Their kernels go through the Metal compiler at build time, so device-code errors show up during the build, at the right `.cu` line.
- `.cpp`, `.c`, `.o` and `.a` inputs pass through to clang.
- NVIDIA-only flags (`-arch`, `-gencode`, `-rdc`, `--use_fast_math`, `-lcudart`, `-lcublas`, …) are accepted and ignored.
- `-lGL`, `-lGLU` and `-lglut` map to the macOS OpenGL and GLUT frameworks.
- `-fopenmp` uses Homebrew's libomp if it is installed. Otherwise it falls back to serial stubs, and OpenMP regions run on one thread.
- `-I` directories are also searched for headers that contain device code (for example `helper_math.h`).

### Driver-API modules

```bash
tools/sillynvcc -fatbin kernels.cu -o kernels.fatbin   # also -cubin / -ptx
```

`cuModuleLoad("kernels.fatbin")` loads this file. NVRTC produces the same format at run time.

### CMake

Inside this project's CMake build:

```cmake
sillycuda_add_executable(myapp ${CMAKE_CURRENT_SOURCE_DIR}/myapp.cu)
```

## Programs that `dlopen` the CUDA driver

Some programs load `libcuda` at run time instead of linking it. Run them against the drop-in library:

```bash
DYLD_LIBRARY_PATH=build ./program
```

## Environment variables

| Variable | Effect |
| :--- | :--- |
| `SILLYCC_METAL` | Metal compiler to use instead of `xcrun metal` (for example a toolchain outside Xcode). Without any compiler, kernels compile at first launch. |
| `SILLYNVCC_VERBOSE` | Print every command `sillynvcc` runs. |
| `MTL_DEBUG_LAYER=1`, `MTL_SHADER_VALIDATION=1` | Apple's Metal validation. Useful to catch out-of-bounds kernel accesses. |

## Benchmarks

```bash
tools/sillynvcc -O2 bench/bench.cu -lcublas -o build/sillybench && build/sillybench
python3 bench/mlx_baseline.py   # same operations in MLX, for comparison
```

Every benchmark checks its result. Numbers on an M4 Mac mini:

| Benchmark | sillyCUDA | MLX |
| :--- | ---: | ---: |
| Copy bandwidth | ~94 GB/s | ~81 GB/s |
| Reduction bandwidth | ~97 GB/s | ~79 GB/s |
| Launch + sync round trip | ~97 µs | ~178 µs (tiny op) |
| Queued launch | ~0.5 µs | — |
| Tiled SGEMM written in CUDA | ~555 GFLOP/s | — |
| `cublasSgemm` (MPS) vs `mx.matmul` | ~2.8 TFLOP/s | ~3.0 TFLOP/s |

## Troubleshooting

- **`kernel 'k' failed to compile for Metal`**: the message includes Metal's error and the generated `.metal` line. Common causes are features Metal lacks: `double`, inline `asm`, and virtual functions.
- **`cannot build kernel ... 'double' is not supported`** at run time: the kernel uses fp64. Programs that check the device first will skip it.
- **Wrong results with host pointers**: a kernel can only reach the host allocation that contains the pointer it was given. Allocate with `cudaMalloc` or `cudaMallocManaged` when in doubt.
