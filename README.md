# sillyCUDA

**A compatibility runtime to execute CUDA code on Apple Silicon chips by translating calls to Metal.**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Platform](https://img.shields.io/badge/Platform-macOS%2013%2B-lightgrey)](https://developer.apple.com/metal/)

## 📖 About

**sillyCUDA** is an open-source research project designed to bridge the gap between NVIDIA's proprietary CUDA ecosystem and Apple's Metal API. The goal is to build a translation layer that intercepts standard CUDA calls and executes them on Apple Silicon (M1/M2/M3/M4) GPUs using Metal Compute.

This project is primarily an educational journey into GPU architecture, driver development, and cross-platform compatibility. It is **not** intended to replace NVIDIA hardware for high-performance enterprise workloads, but rather to allow students, researchers, and "Mac enjoyers" to run and study CUDA kernels without needing a dedicated green team GPU.

> **Read the full introduction story on Medium:** > [Introducing sillyCUDA: My Quest to Learn CUDA as a Mac Enjoyer](https://medium.com/@doidylouis/introducing-sillycuda-my-quest-to-learn-cuda-as-a-mac-enjoyer-38a28dc725d4)

## 🏗 Architecture

sillyCUDA operates by mimicking the CUDA C API and translating logic in real-time. The architecture consists of three main components:

1. **The Runtime (`cuda_runtime_api`)**: 
   - Intercepts standard calls like `cudaMalloc` and `cudaLaunchKernel`.
   - Manages memory allocation via `MTLBuffer` instead of NVIDIA drivers.
2. **The Translator**: 
   - Parses CUDA kernels (C++ dialect).
   - Generates an Abstract Syntax Tree (AST).
   - Transpiles logic into valid **Metal Shading Language (MSL)**.
3. **The Metal Backend**: 
   - Handles the execution pipeline on Apple Silicon.
   - Manages command queues and compute states.

## 🚀 Status & Roadmap

Currently, the project is in the **initial development phase**.

- **Phase 1:** Mastering GPU Architecture & Basics (Vector Add, Matrix Mult).
- **Phase 2:** Native Metal reimplementation of CUDA concepts.
- **Phase 3 (Current Goal):** The "Vertical Slice" — getting a standard Vector Addition CUDA program to compile and run on macOS without modifying source code.

### Scope & Limitations (v1.0 Goals)

| Feature | Status |
| :--- | :--- |
| Basic memory management (`malloc`, `memcpy`) | ✅ Planned |
| Kernel launches | ✅ Planned |
| Simple math operations | ✅ Planned |
| Templated kernels (explicit `<args>` at launch) | ✅ Done |
| Shared memory, atomics, warp shuffles and votes | ✅ Done |
| Streams, events, host callbacks, `cudaLaunchKernel` | ✅ Done |
| Device `printf` and `assert` | ✅ Done |
| Cooperative groups (block, tiles), `cub::BlockReduce`, `cuda::atomic_ref` | ✅ Done |
| fp16 (`half`, `half2`) | ✅ Done |
| Textures and surfaces (arrays, pitched, linear, layered, cubemap, 3D) | ✅ Done |
| Driver API (`cuda.h`: modules, `cuLaunchKernel`, arrays, texture objects) | ✅ Done |
| NVRTC (runtime compilation of CUDA source) | ✅ Done |
| cuBLAS subset (gemv, gemm, axpy, dot; Sgemm on the GPU via MPS, the rest on Accelerate; stream-ordered) | ✅ Done |
| OpenMP without libomp (spec's serial stub routines, one thread) | ✅ Done |
| CUDA IPC (`cudaIpc*` memory and interprocess events) | ✅ Done |
| PTX JIT (`cuModuleLoadData` on PTX: scalar subset) | ✅ Done |
| Drop-in `libcuda.dylib` for programs that `dlopen` the driver | ✅ Done |
| OpenGL interop (`cuda_gl_interop.h`: buffers and textures) | ✅ Done (copies at map/unmap) |
| Grid-wide sync / cooperative launch | ❌ Metal can't guarantee co-resident blocks |
| Virtual memory management (`cuMemMap` & co.) | ❌ Metal can't map memory at chosen addresses |
| Double precision in kernels | ❌ Apple GPUs have no fp64 (such kernels build with a warning; launching them fails) |

Of NVIDIA's 37 `cuda-samples` intro programs, 32 build and pass unmodified, and 4 more correctly waive (simpleP2P needs 2 GPUs, simpleAttributes needs persisting L2, vectorAddMMAP needs virtual memory management, simpleAWBarrier needs cooperative launch). Notes: the OpenMP samples run single-threaded unless libomp is installed; simpleMPI passes against Open MPI with 1, 2 and 4 ranks (`mpirun -np 4`; build with `$(mpicxx --showme:compile) $(mpicxx --showme:link)`); the OpenGL samples' headless outputs were checked against CPU models of their kernels, not NVIDIA's reference files (whose own tolerance checks accept almost anything). simpleIPC's source rejects non-Linux/Windows systems (`#error`) and waives on ARM; a copy with only those guards widened passes.

Beyond the intro set, 21 of the other 133 samples build and pass unmodified (deviceQuery, alignedTypes, histogram, scan, scalarProd, sortingNetworks, convolutionSeparable, boxFilter, bilateralFilter, recursiveGaussian, imageDenoising, Mandelbrot, simpleGL, SobolQRNG, quasirandomGenerator, fastWalshTransform, dwtHaar1D, threadMigration, StreamPriorities, streamOrderedAllocation, LargeKernelParameter). Most of the rest need what sillyCUDA doesn't provide: cuFFT/cuRAND/cuSPARSE/Thrust/newer CUB headers, NVVM/nvJitLink, D3D/Vulkan/EGL/NvSci, fp64, inline PTX, tensor cores, dynamic parallelism, CUDA Graphs, or multiple GPUs.

CUDA IPC: `cudaMalloc` memory is named POSIX shared memory (`/sillym.<pid>.<n>`), so `cudaIpcGetMemHandle` can name it to another process; interprocess events share a page of record/completion counters, and cross-process waits poll it. Names are unlinked by `cudaFree`, `cudaEventDestroy` and normal exit; a crashed process leaves its names until reboot.

Driver-API programs load kernels from a module or from PTX (translated to Metal on load by `tools/ptx2msl.py`). Programs that `dlopen` NVIDIA's driver run on `build/libcuda.dylib` with `DYLD_LIBRARY_PATH=build`. Driver-API modules: `sillynvcc -fatbin kernels.cu -o kernels.fatbin` (also `-cubin`/`-ptx`) writes one that `cuModuleLoad` accepts; NVRTC produces the same format at run time.

If `xcrun metal` reports a missing Metal Toolchain (common right after an Xcode update), run `xcodebuild -downloadComponent MetalToolchain`, or point `SILLYCC_METAL` at a `metal` binary. Without one, kernels still work but compile at first launch instead of at build time.

**Target Performance:** ~50% of native Metal execution speed.

## 🛠 Building & Installation

*Requirements: macOS 13+, Xcode Command Line Tools, CMake.*

```bash
# Clone the repository
git clone [https://github.com/lwi00/sillyCUDA.git](https://github.com/lwi00/sillyCUDA.git)
cd sillyCUDA

# Create build directory
mkdir build && cd build

# Configure and build
cmake ..
make
```

Run the test suite with `ctest --test-dir build --output-on-failure`.

### Compiling your own `.cu` files

`tools/sillynvcc` works like `nvcc`: it translates kernels to Metal, checks them with the Metal compiler at build time, and links the runtime. GPU-architecture flags (`-arch`, `-gencode`, ...) are accepted and ignored.

```bash
tools/sillynvcc vectorAdd.cu -o vectorAdd -run
```

### Benchmarks

`bench/bench.cu` measures launch overhead, allocation, copies, memory bandwidth, reduction and SGEMM, and checks every result. `bench/mlx_baseline.py` runs the same operations natively in MLX for comparison.

```bash
tools/sillynvcc -O2 bench/bench.cu -lcublas -o build/sillybench && build/sillybench
python3 bench/mlx_baseline.py
```

On an M4 Mac mini: ~94 GB/s copy and reduction bandwidth (MLX: ~80), 0.5 µs per queued launch, ~97 µs launch+sync round trip (MLX tiny op: ~178 µs), 555 GFLOP/s for a CUDA shared-memory tiled SGEMM, against 3 TFLOP/s for MLX's tuned matmul. `cublasSgemm` runs on the GPU through Metal Performance Shaders: ~2.8 TFLOP/s.

## 🤝 Contributing
This is an open journey! Whether you are a student learning compilers, a graphics engineer, contributions are welcome.

- Report Bugs: Open an issue if you find something broken (there will be many).

- Discuss: Share ideas on how to improve the translation layer.

## 📄 License
This project is licensed under the Apache 2.0 License. See the LICENSE file for details.

Made with ❤️ and ☕️ by lwi00.