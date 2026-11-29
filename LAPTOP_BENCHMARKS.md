# Jarvis laptop baseline

Measured 2026-11-29. Jarvis runs Windows 11 with an Intel Core i7-1065G7
(4 cores, 8 threads), 24 GiB of RAM, Intel Iris Plus graphics, and a 2 GiB
GeForce MX330 (Pascal, compute capability 6.1, PCIe 3.0 ×4 maximum reported).
The native NVIDIA driver was 582.66 and the CUDA toolkit was 12.4. Ubuntu WSL2
exposed about 11 GiB of RAM and OpenBLAS 0.3.26. Windows Vulkan enumerated the
Intel Iris Plus as a Vulkan 1.2 device. The integrated GPU timing below used
DirectML on D3D12 and explicitly selected the Intel unified-memory adapter.

## FP32 matrix operations

The three shapes are representative of a 256×256 FLUX.2 Klein 4B generation.
For each shape, the benchmark runs one warmup and reports the median of nine
synchronized calls. It checks sample output values against a double-precision
dot product. Input and output are FP32, and the weights are generated in BF16
then widened to the same FP32 values on each backend.

| Projection (rows × input × output) | OpenBLAS FP32, best of 4/8 threads | MX330 resident | MX330 FP32 weight upload | MX330 BF16 upload and widen | MX330 BF16 full round trip | Iris Plus DirectML resident |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 gate (512 × 2560 × 9728) | 144.6 ms | 36.9 ms | 68.6 ms | 55.2 ms | 64.0 ms | 74.5 ms |
| FLUX.2 fused input (768 × 3072 × 27648) | 450.7 ms | 194.0 ms | 304.8 ms | 262.9 ms | 286.7 ms | 640.1 ms |
| FLUX.2 fused output (768 × 12288 × 3072) | 260.9 ms | 82.5 ms | 129.9 ms | 114.9 ms | 127.2 ms | 325.7 ms |

The MX330's full round trip includes moving input activations and BF16 weights to
the GPU, widening weights on-device, running FP32 GEMM, and returning the FP32
result. It ran **1.6–2.3× faster** than CPU FP32 GEMM on these three shapes.
This supports prototyping selective large-matrix offload. Test smaller shapes
before choosing an offload threshold. The largest projection uses about 576 MiB
for explicit CUDA buffers, with additional memory used by the runtime and
cuBLAS. Time to read and stage weights from disk and the memory needed by the
rest of Iris are outside this probe.

The Iris Plus won the Qwen3 projection and lost both FLUX.2 projections with
the inputs already resident. Shared RAM can help with capacity. For this
laptop, the evidence favors testing MX330 offload first. The DirectML numbers
describe this FP32 path and driver.

These results cover isolated projections. Attention, normalization, VAE,
checkpoint I/O, thermal behavior over a whole image, and interactions between
layers can change the end-to-end outcome. Windows GPU runs and WSL CPU runs were
measured separately. Each timing is from one warmup-and-repeat series.

## Reproduce

Use [debug/bench_laptop_gemm.cpp](debug/bench_laptop_gemm.cpp). All times are
printed as CSV. Build the CPU probe in Ubuntu WSL with OpenBLAS development
headers installed:

```sh
g++ -O3 -march=native debug/bench_laptop_gemm.cpp \
    $(pkg-config --cflags --libs openblas) -o iris-gemm-cpu
OPENBLAS_NUM_THREADS=4 ./iris-gemm-cpu 9
OPENBLAS_NUM_THREADS=8 ./iris-gemm-cpu 9
```

Build the GPU probes in an x64 Visual Studio Developer Command Prompt:

```bat
nvcc -O3 -std=c++17 -arch=sm_61 -x cu debug\bench_laptop_gemm.cpp -lcublas -o iris-gemm-cuda.exe
iris-gemm-cuda.exe 9
cl /nologo /O2 /std:c++17 /EHsc /DIRIS_BENCH_DIRECTML debug\bench_laptop_gemm.cpp /Fe:iris-gemm-intel.exe /link d3d12.lib dxgi.lib directml.lib
iris-gemm-intel.exe 9
```

Jarvis had Visual Studio 2026, newer than the CUDA 12.4 host compiler support
range. The NVCC command above needed
`-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`
for the probe. Use a host compiler supported by your CUDA toolkit for a
regular build.

## Full image baseline

Iris Lite built successfully with `make blas` in Jarvis's Ubuntu WSL. Its local
FLUX.2 cache contained revision references and no checkpoint files. The
workstation has the checkpoint, but a 32 MiB SSH transfer probe took about
13 seconds, putting a 15 GiB transfer on the order of an hour or more at that
rate. Repeat the full image run once the checkpoint is available on Jarvis:

```sh
OPENBLAS_NUM_THREADS=8 ./iris -d /path/to/flux-klein-4b \
    -p "A red apple on a wooden table" --seed 123 --steps 4 \
    -W 256 -H 256 -o jarvis-flux2-cpu.png -v
```

Then compare the same workload with a prototype that offloads large
transformer projections to the MX330 while keeping the other operations on
the CPU. The existing Iris CUDA backend uses Ampere-class BF16 GPU
operations. This Pascal probe uses BF16 storage and FP32 compute.
