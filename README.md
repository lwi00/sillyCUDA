# sillyCUDA

**A compatibility runtime to execute CUDA code on Apple Silicon chips by translating calls to Metal.**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Platform](https://img.shields.io/badge/Platform-macOS%2013%2B-lightgrey)](https://developer.apple.com/metal/)

## 📖 About

**sillyCUDA** is an open-source research project designed to bridge the gap between NVIDIA's proprietary CUDA ecosystem and Apple's Metal API. The goal is to build a translation layer that intercepts standard CUDA calls and executes them on Apple Silicon (M1/M2/M3/M4) GPUs using Metal Compute.

This project is primarily an educational journey into GPU architecture, driver development, and cross-platform compatibility. It is **not** intended to replace NVIDIA hardware for high-performance enterprise workloads, but rather to allow students, researchers, and "Mac enjoyers" to run and study CUDA kernels without needing a dedicated green team GPU.

> **Read the full introduction story on Medium:** > [Introducing sillyCUDA: My Quest to Learn CUDA as a Mac Enjoyer](https://medium.com/@doidylouis/introducing-sillycuda-my-quest-to-learn-cuda-as-a-mac-enjoyer-38a28dc725d4)

## ✨ Highlights

- **Unmodified CUDA source.** `tools/sillynvcc` is an nvcc-style driver: `sillynvcc vectorAdd.cu -o vectorAdd -run`.
- **Runtime and driver APIs.** Memory, streams, events, textures, IPC, NVRTC, PTX JIT, and a drop-in `libcuda.dylib`.
- **Kernel features.** Shared memory, atomics, warp shuffles and votes, templates, cooperative groups, `printf`/`assert`, fp16.
- **cuBLAS subset.** `cublasSgemm` runs on Metal Performance Shaders at ~2.8 TFLOP/s on an M4.
- **Tested against NVIDIA's own samples.** 32 of the 37 intro samples, and 21 of the other 133, build and pass unmodified.

## 🚀 Quick start

*Requirements: macOS 13+ on Apple Silicon, Xcode Command Line Tools (with the Metal toolchain), CMake 3.20+, Python 3.*

```bash
git clone https://github.com/lwi00/sillyCUDA.git
cd sillyCUDA
cmake -S . -B build && cmake --build build
ctest --test-dir build --output-on-failure

tools/sillynvcc tests/vector_add_sample.cu -o build/vectorAdd -run
```

## 🏗 How it works

1. **The translator** (`tools/sillycc.py`) splits each `.cu` file into host C++ and Metal Shading Language kernels. The Metal compiler checks the kernels at build time.
2. **The runtime** (`src/`) implements the CUDA runtime and driver APIs on Metal, using Apple Silicon's unified memory: a device pointer is just the address of a Metal buffer.
3. **The device library** (`tools/silly_device.metal`) provides CUDA's built-ins (atomics, warp functions, cooperative groups, `printf`, fp16, textures) in Metal.

## 📚 Documentation

| Doc | Contents |
| :--- | :--- |
| [docs/usage.md](docs/usage.md) | Building, `sillynvcc` flags, CMake, `libcuda.dylib`, environment variables, benchmarks, troubleshooting |
| [docs/architecture.md](docs/architecture.md) | How the translator and runtime work |
| [docs/compatibility.md](docs/compatibility.md) | Supported features, limitations, NVIDIA sample results |
| [CHANGELOG.md](CHANGELOG.md) | What changed |

## ⚠️ Limitations

Some CUDA features can't be built on Metal:
- **fp64:** Apple GPUs have no double precision.
- **Grid-wide sync and cooperative launch:** Metal doesn't guarantee that all blocks are resident at once.
- **Virtual memory management:** Metal can't map memory at chosen addresses.
- **Multiple GPUs:** there is only one.

Also not supported: NVIDIA's libraries beyond the cuBLAS subset (cuFFT, cuRAND, Thrust…), tensor cores, inline PTX, and CUDA Graphs (not yet). See [docs/compatibility.md](docs/compatibility.md).

## 📊 Performance

Results on an M4 Mac mini, from `bench/bench.cu`, compared with native MLX:

| | sillyCUDA | MLX |
| :--- | ---: | ---: |
| Memory bandwidth (copy) | ~94 GB/s | ~81 GB/s |
| Launch + sync round trip | ~97 µs | ~178 µs |
| SGEMM (`cublasSgemm` vs `mx.matmul`) | ~2.8 TFLOP/s | ~3.0 TFLOP/s |

## 🤝 Contributing
This is an open journey! Whether you are a student learning compilers, a graphics engineer, contributions are welcome.

- Report Bugs: Open an issue if you find something broken (there will be many).

- Discuss: Share ideas on how to improve the translation layer.

## 📄 License
This project is licensed under the Apache 2.0 License. See the LICENSE file for details.

Made with ❤️ and ☕️ by lwi00.