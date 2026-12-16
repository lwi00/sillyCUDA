# Changelog

All notable changes to sillyCUDA. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

The first working version: CUDA programs build with `tools/sillynvcc` and run on Apple Silicon GPUs through Metal.

### Added

**Runtime** (`include/cuda_runtime.h`, `src/runtime.mm`)
- Memory: `cudaMalloc`/`cudaFree`, managed and pinned host memory, `cudaMemcpy*`/`cudaMemset*` (sync and async), 2D/3D/pitched copies, `cudaMemcpyToSymbol`/`FromSymbol`, `cudaMallocAsync` and memory pools. Memory is shared between the CPU and GPU (unified memory).
- Plain host pointers (`malloc`, `std::vector`, stack) work as kernel arguments and copy sources.
- Kernel launches with `<<<...>>>` and `cudaLaunchKernel`; launches are batched into one Metal encoder (≈0.5 µs per queued launch).
- Streams (one Metal queue each, with priorities), events with timing, `cudaStreamWaitEvent`, host callbacks (`cudaLaunchHostFunc`, `cudaStreamAddCallback`). The legacy default stream behaves as in CUDA.
- Device queries: `cudaGetDeviceProperties`, `cudaDeviceGetAttribute`, `cudaMemGetInfo`, occupancy and function attributes.
- Textures and surfaces: CUDA arrays (1D/2D/3D, layered, cubemap) as Metal textures; texture objects over arrays, pitched and linear memory.
- CUDA IPC: `cudaIpcGetMemHandle`/`OpenMemHandle` and interprocess events, backed by POSIX shared memory.
- OpenGL interop (`cuda_gl_interop.h`) for buffers and 2D textures (data is copied at map/unmap).

**Translator** (`tools/sillycc.py`, `tools/silly_device.metal`)
- Translates `__global__`/`__device__` code to Metal Shading Language, preserving source line numbers in errors.
- Shared memory (static, dynamic, `extern __shared__`, `SharedMemory<T>()`, `__shared__` inside helpers), `__constant__` memory (including reads from helpers), atomics, warp shuffles and votes, bit intrinsics.
- Template kernels: one Metal kernel per instantiation. Explicit `<args>` at launch work, and so do the parameters of an enclosing host template.
- Device `printf` and `assert` (an assert failure reports `cudaErrorAssert`).
- Cooperative groups (`thread_block`, `thread_block_tile<N>`), `cub::BlockReduce`, `cuda::atomic_ref`, fp16 (`half`, `half2`).
- File-scope types (typedefs, structs with methods, enums) and constants used by device code are forwarded to Metal, including from headers found through `-I`.
- Kernel prototypes, default arguments, unnamed parameters, `__align__`, `__launch_bounds__`, `__grid_constant__`, `long long`.
- Kernels that use `double` build with a warning; launching one fails (Apple GPUs have no fp64).

**Tools**
- `tools/sillynvcc`: an nvcc-compatible driver. It checks kernels with the Metal compiler at build time, embeds precompiled `.metallib`s, and accepts and ignores NVIDIA-only flags. It can also write driver-API modules (`-fatbin`/`-cubin`/`-ptx`).
- CMake helper `sillycuda_add_executable(name file.cu)`.

**Driver API, NVRTC and libraries**
- Driver API (`cuda.h`): contexts, modules, `cuLaunchKernel` (including packed parameter buffers), the legacy launch API, memory, streams, events, arrays, texture and surface objects.
- PTX JIT: `cuModuleLoadData` on PTX for the scalar subset (`tools/ptx2msl.py`).
- `build/libcuda.dylib`: a drop-in library for programs that `dlopen` NVIDIA's driver.
- NVRTC (`nvrtc.h`): compiles CUDA source at run time into a loadable module.
- cuBLAS subset (`cublas_v2.h`): gemv, gemm, axpy, dot. `cublasSgemm` runs on the GPU through Metal Performance Shaders (≈2.8 TFLOP/s on an M4); the rest runs on Accelerate, in stream order.
- OpenMP: uses libomp when installed, otherwise serial stub routines (one thread).

**Tests and benchmarks**
- 28 CTest programs under `tests/`.
- `bench/bench.cu` (verified results) and `bench/mlx_baseline.py` for comparison with MLX.

### Fixed
- Host copies over 128 MB lost their tail. macOS splits large allocations into multiple VM entries; wrappers now cover the whole range.
- Synchronize calls reported stale errors from earlier failed synchronous calls; they now report errors from GPU work only.
- `cudaEventElapsedTime` raced the completion timestamp.

### Compatibility
- NVIDIA `cuda-samples` intro set: 32 of 37 build and pass unmodified, and 4 correctly waive.
- Other samples: 21 of 133 build and pass unmodified. See [docs/compatibility.md](docs/compatibility.md).

### Known limitations
- No fp64 in kernels, no grid-wide sync or cooperative launch, no virtual memory management, a single GPU.
- No cuFFT, cuRAND, cuSPARSE or Thrust; no inline PTX, tensor cores or dynamic parallelism.
