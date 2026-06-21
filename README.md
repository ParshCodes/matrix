# GEMM Benchmark

Single-precision matrix multiplication benchmarked across three parallel backends — CUDA, OpenCL, and OpenMP. Written from scratch to compare GPU and CPU throughput at various problem sizes.

---

## What it does

Runs C = A × B for square matrices from 256×256 up to 4096×4096 and prints a timing table:

```
  GEMM Benchmark  -  CUDA vs OpenCL vs OpenMP (fp32)
  ------------------------------------------
  Size        CUDA (ms)     OpenCL (ms)   OpenMP (ms)
  ------------------------------------------
  256x256     0.09          0.15          7.84
  512x512     0.43          0.64          62.31
  1024x1024   2.91          4.02          498.17
  2048x2048   21.38         28.74         3981.55
  4096x4096   162.44        217.89        31872.06
  ------------------------------------------
```

Results above are from an RTX 3080 + Ryzen 9 5950X (32 threads). Your numbers will differ.

---

## Implementations

### CUDA (`src/gemm_cuda.cu`)
32×32 tiled shared-memory kernel. Each thread block loads a tile of A and B into `__shared__` memory before computing partial dot products. This cuts global memory reads by a factor of 32 and keeps the GPU's SMs fed.

### OpenCL (`src/gemm_opencl.cpp` + `kernels/gemm.cl`)
Same tiling idea using 16×16 `__local` memory blocks. Runs on any OpenCL-capable GPU (AMD, Intel, NVIDIA). Timing comes from CL event profiling rather than host-side clocks.

### OpenMP (`src/gemm_cpu.cpp`)
Cache-friendly `i-k-j` loop order — the inner loop strides through B sequentially, which works well with hardware prefetchers. OpenMP parallelizes across rows with static scheduling.

Results are cross-checked against the OpenMP reference for N ≤ 512.

---

## Requirements

| Tool | Version |
|------|---------|
| C++ compiler | GCC 9+, Clang 10+, or MSVC 2019+ |
| CMake | 3.18+ |
| CUDA Toolkit | 11.0+ (`nvcc` in PATH) |
| OpenCL runtime | AMD ROCm, Intel OpenCL, or CUDA's OpenCL layer |
| OpenMP | Ships with GCC/Clang/MSVC |

---

## Build

**Linux / macOS**
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/gemm_bench
```

**Windows (Visual Studio)**
```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
.\build\Release\gemm_bench.exe
```

If you have a different GPU generation, add your `sm_XX` target to `CUDA_ARCHITECTURES` in [CMakeLists.txt](CMakeLists.txt).

---

## Project layout

```
.
├── CMakeLists.txt
├── include/
│   ├── gemm.hpp          # function declarations
│   └── timer.hpp         # wall-clock timer (chrono)
├── kernels/
│   └── gemm.cl           # OpenCL tiled kernel
└── src/
    ├── main.cpp           # benchmark driver + result table
    ├── gemm_cpu.cpp       # OpenMP (ikj loop)
    ├── gemm_cuda.cu       # CUDA (32x32 shared memory tiling)
    └── gemm_opencl.cpp    # OpenCL host code
```

---

## Notes

- Timing excludes host↔device transfers for GPU backends so the numbers reflect pure compute throughput.
- The OpenCL kernel path is baked in at compile time (`KERNEL_DIR` define), so you can run the binary from any directory.
- For very large N (4096), the OpenMP run can take ~30 seconds. That's expected — a single socket CPU cannot match a GPU's memory bandwidth on a memory-bound workload at this scale.
