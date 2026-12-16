# Compatibility

## Feature support

| Feature | Status |
| :--- | :--- |
| Memory management (`cudaMalloc`, `cudaMemcpy*`, managed, pinned, pitched, 2D/3D, async, pools) | ✅ |
| Kernel launches (`<<<>>>`, `cudaLaunchKernel`), dynamic shared memory | ✅ |
| Templated kernels (explicit `<args>`, or a host template's parameters) | ✅ |
| Shared memory, `__constant__`, atomics, warp shuffles and votes | ✅ |
| Streams (with priorities), events, host callbacks | ✅ |
| Device `printf` and `assert` | ✅ |
| Cooperative groups (block, tiles), `cub::BlockReduce`, `cuda::atomic_ref` | ✅ |
| fp16 (`half`, `half2`) | ✅ |
| Textures and surfaces (arrays, pitched, linear, layered, cubemap, 3D) | ✅ |
| Driver API (`cuda.h`: modules, `cuLaunchKernel`, arrays, texture objects) | ✅ |
| NVRTC | ✅ |
| PTX JIT (`cuModuleLoadData` on PTX) | ✅ scalar subset |
| Drop-in `libcuda.dylib` | ✅ |
| cuBLAS: gemv, gemm, axpy, dot | ✅ (Sgemm on the GPU via MPS, the rest on Accelerate) |
| CUDA IPC (memory handles, interprocess events) | ✅ |
| OpenGL interop | ✅ copies at map/unmap |
| OpenMP | ✅ libomp, or one thread without it |
| Double precision in kernels | ❌ Apple GPUs have no fp64. Such kernels build with a warning, and launching one fails. |
| Grid-wide sync / cooperative launch | ❌ Metal can't guarantee co-resident blocks |
| Virtual memory management (`cuMemMap` & co.) | ❌ Metal can't map memory at chosen addresses |
| Multiple GPUs, peer access | ❌ one GPU |
| CUDA Graphs | ❌ not yet |
| Tensor cores (`wmma`), bf16, inline PTX `asm`, dynamic parallelism | ❌ |
| cuFFT, cuRAND, cuSPARSE, Thrust, newer CUB device algorithms | ❌ |
| Direct3D, Vulkan, EGL, NvSci interop | ❌ not on macOS |

## NVIDIA cuda-samples

All results below come from building and running NVIDIA's [cuda-samples](https://github.com/NVIDIA/cuda-samples) unmodified, with each sample's own arguments, on an M4 Mac mini.

### Introduction (37 samples): 32 pass, 1 passes with a patch, 4 waive

**Pass:** asyncAPI, clock, cudaOpenMP, fp16ScalarProduct, matrixMul, matrixMulDrv, matrixMulDynlinkJIT, simpleAssert, simpleAtomicIntrinsics, simpleCallback, simpleCooperativeGroups, simpleCubemapTexture, simpleCUDA2GL, simpleDrvRuntime, simpleLayeredTexture, simpleMPI, simpleMultiCopy, simpleMultiGPU, simplePitchLinearTexture, simplePrintf, simpleStreams, simpleSurfaceWrite, simpleTexture, simpleTexture3D, simpleTextureDrv, simpleVoteIntrinsics, simpleZeroCopy, systemWideAtomics, UnifiedMemoryStreams, vectorAdd, vectorAddDrv, vectorAdd_nvrtc.

**Waive correctly** (the sample checks for a feature and skips itself):
- simpleP2P: needs 2 GPUs.
- simpleAttributes: needs persisting L2.
- vectorAddMMAP: needs virtual memory management.
- simpleAWBarrier: needs cooperative launch.

**Passes with a patch:** simpleIPC. Its source rejects non-Linux/Windows systems (`#error`); a copy with only those guards widened passes.

Notes:
- The OpenMP samples run single-threaded unless libomp is installed.
- simpleMPI passes against Open MPI with 1, 2 and 4 ranks. Build it with `$(mpicxx --showme:compile) $(mpicxx --showme:link)`.
- The OpenGL samples' headless outputs were checked against CPU models of their kernels. NVIDIA's reference files weren't used, because their own tolerance checks accept almost anything.

### Other categories (133 samples): 21 pass

**Pass:** alignedTypes, bilateralFilter, boxFilter, convolutionSeparable, deviceQuery, dwtHaar1D, fastWalshTransform, histogram, imageDenoising, LargeKernelParameter, Mandelbrot, quasirandomGenerator, recursiveGaussian, scalarProd, scan, simpleGL, SobolQRNG, sortingNetworks, StreamPriorities, streamOrderedAllocation, threadMigration.

Most of the rest depend on something sillyCUDA doesn't provide:
- NVIDIA libraries: cuFFT, cuRAND, cuSPARSE, Thrust, newer CUB.
- Compilers and platforms: NVVM, nvJitLink, D3D, Vulkan, EGL, NvSci.
- Hardware features: fp64, inline PTX, tensor cores, dynamic parallelism, multiple GPUs.
- CUDA Graphs.

A smaller group fails on translator gaps that could be closed:
- function-pointer launches;
- `memcpy` in device code;
- texture objects passed into helper functions;
- kernels defined in a different `.cu` file than their launch.
