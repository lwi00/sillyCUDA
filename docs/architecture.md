# How sillyCUDA works

sillyCUDA turns a CUDA program into a normal macOS program in two steps. At build time, it translates the CUDA source into Metal. At run time, a library implements the CUDA API on top of Metal.

```
 vectorAdd.cu ──sillycc──┬── host C++ (kernel launches → silly_launch calls)──clang──┐
                         └── one Metal kernel per __global__ ──xcrun metal──► .metallib (embedded)
                                                                                  │
                                  libsillycuda (runtime.mm, driver.mm, …) ◄───────┘ link
                                           │
                                     Metal / MPS on the Apple GPU
```

## Components

| Path | Role |
| :--- | :--- |
| `tools/sillycc.py` | CUDA → MSL translator. Splits the source into host C++ and Metal kernels. |
| `tools/silly_device.metal` | Device library prepended to every kernel: CUDA built-ins, atomics, warp functions, cooperative groups, `printf`, fp16, texture helpers. |
| `tools/sillynvcc` | nvcc-style driver. Translates, compiles kernels with `xcrun metal`, compiles host code with clang, links the runtime. |
| `tools/ptx2msl.py` | PTX → MSL for the scalar subset, used by `cuModuleLoadData` on PTX. |
| `src/runtime.mm` | CUDA runtime API: memory, launches, streams, events, textures, IPC. |
| `src/driver.mm`, `src/driver_abi.mm` | Driver API (`cuda.h`), NVRTC, and libcuda's exported ABI for the drop-in `libcuda.dylib`. |
| `src/cublas.mm` | cuBLAS subset (MPS for SGEMM, Accelerate for the rest). |
| `src/gl_interop.mm` | OpenGL interop. |
| `include/` | CUDA headers: `cuda_runtime.h`, `cuda.h`, `cuda_fp16.h`, `cooperative_groups.h`, `cub/`, `cuda/`, `nvrtc.h`, `cublas_v2.h`, … |

## The translator

`sillycc` is not a full C++ compiler. It is a careful text-level translator that relies on clang (for the host) and the Metal compiler (for the device) to do the real parsing:

1. **Preprocessing.** It inlines quoted headers that contain device code, strips comments, and resolves `#if 0`/`#if 1`.
2. **Device helpers.** `__device__` functions become Metal functions. Each helper:
   - gets the CUDA built-ins (`threadIdx`, …) as extra parameters when it uses them;
   - gets one overload per address space for each reference or pointer parameter;
   - receives any `__constant__` symbols it reads as parameters.
3. **Kernels.** Each `__global__` function becomes a Metal `kernel`. Its parameters become buffer bindings, and its scalar parameters become mutable locals. `__shared__` variables become `threadgroup` memory. Template kernels get one Metal kernel per instantiation the host uses.
4. **Types.** File-scope types that device code uses are copied into the Metal source. Struct methods get `device`/`threadgroup`/`constant` overloads of `this`, because Metal fixes the address space of `this`.
5. **Host side.** Each `k<<<grid, block, smem, stream>>>(args)` becomes a `silly_launch(...)` call that carries the kernel's Metal source and its precompiled library.

Kernel source lines are preserved, so Metal errors point at the original `.cu` line.

## The runtime

- **Memory.** Apple Silicon has unified memory, so a device pointer is the CPU address of an `MTLBuffer`'s contents. `cudaMalloc` allocates named POSIX shared memory (which makes IPC possible) wrapped as a no-copy buffer. Plain host pointers are wrapped on demand, one cached wrapper per VM region.
- **Launches.** Each stream has a Metal command queue. Launches are batched into one compute encoder and submitted when the GPU goes idle or every 64 launches. Waits spin briefly on a GPU-signaled `MTLSharedEvent` before blocking.
- **Ordering.** The legacy default stream synchronizes with other streams as in CUDA. Events are `MTLSharedEvent` values. Host callbacks run on a worker thread in stream order.
- **Errors.** Device `printf` and `assert` write to a status buffer that the host drains at sync points. Errors from GPU work are sticky, as in CUDA.

## What can't be mapped

Some CUDA features have no Metal equivalent:
- **fp64:** Apple GPUs have none.
- **Grid-wide sync:** Metal doesn't guarantee that all blocks are resident at once.
- **Virtual memory management:** Metal can't map memory at a chosen address.
- **Not implemented:** tensor cores (`wmma`), inline PTX, dynamic parallelism.

See [compatibility.md](compatibility.md) for the full list.
