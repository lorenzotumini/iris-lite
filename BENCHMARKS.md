# Iris Lite benchmarks

- [Device CUDA integration on 8 GiB and 16 GiB GPUs](#integration-on-2026-11-29)
- [Hybrid CUDA and CPU benchmarks on an MX330 laptop](#mx330-laptop-benchmarks)
- [Historical upstream CUDA comparison](#historical-upstream-cuda-comparison)

## Integration on 2026-11-29

Iris Lite uses the upstream FLUX.3 and device backends. Qwen3,
FLUX.2, FLUX.3 and Z-Image check free device memory before loading large weight
sets. When residency would leave less than 2 GiB free, they stream layers or
blocks and keep the activations on the device. Metal retains its residency
policy. The reserve is a heuristic and the required workspace grows with
resolution and reference count.

Z-Image uploads large BF16 matrices directly from the mapped checkpoint.
Its CPU fallback expands one block at a time if device inference has to fall
back. Final image decoding can release the transformer and retry on the GPU
after an allocation failure. If the transformer was released, the next image
reloads it. Convolution and attention scratch can use smaller tiles when an
allocation fails.

See the [low-memory roadmap](LOW_MEMORY_ROADMAP.md) for planned experiments.

Validation on the integration build used the same prompt, seed, checkpoints and
step counts as the earlier comparison. These are individual fresh-process runs
with variable filesystem caching. VRAM is sampled per process.

| 1024×1024 workload | GPU | Denoising | Total reported | Peak VRAM |
|---|---|---:|---:|---:|
| FLUX.2 Klein 4B | RTX 5060 Ti 16 GiB | 3.14 s | 6.1 s | 13.35 GiB |
| Z-Image Turbo BF16 | RTX 5060 Ti 16 GiB | 11.04 s | 49.1 s | 12.38 GiB |
| FLUX.2 Klein 4B | Ampere, 8 GiB | 7.47 s | 10.7 s | 6.48 GiB |
| Z-Image Turbo BF16 | Ampere, 8 GiB | 44.23 s | 59.8 s | 6.28 GiB |

All four completed on the GPU. The 5060 Ti ran the Z-Image transformer
resident and retried GPU VAE decoding after releasing it. The 8 GiB GPU streamed
Qwen3 and transformer weights on both models. Both CUDA builds and the CPU OpenBLAS build passed all
three FLUX.2 regression tests. A small synthetic FLUX.3 transformer with
reference conditioning produced identical GPU output with resident and
streamed weights. Full checkpoint FLUX.3 inference and ROCm and Metal runtime
testing remain open.

## MX330 laptop benchmarks

Measured 2026-11-29. The laptop runs Windows 11 with an Intel Core i7-1065G7
(4 cores, 8 threads), 24 GiB of RAM, Intel Iris Plus graphics, and a 2 GiB
GeForce MX330 (Pascal, compute capability 6.1, PCIe 3.0 ×4 maximum reported).
The native NVIDIA driver was 582.66 and the CUDA toolkit was 12.4. Ubuntu WSL2
exposed about 11 GiB of RAM and OpenBLAS 0.3.26. Windows Vulkan enumerated the
Intel Iris Plus as a Vulkan 1.2 device. The integrated GPU timing below used
DirectML on D3D12 and explicitly selected the Intel unified-memory adapter.

### FP32 matrix operations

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

### Reproduce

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

The laptop had Visual Studio 2026, newer than the CUDA 12.4 host compiler support
range. The NVCC command above needed
`-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`
for the probe. Use a host compiler supported by your CUDA toolkit for a
regular build.

### Full-image setup

The tests used the FLUX.2 Klein 4B checkpoint on WSL's ext4 filesystem. Build
`cuda-offload` as described below, then run:

```sh
IRIS_CUDA_OFFLOAD=1 ./iris -d "$HOME/models/flux-klein-4b" \
    -p "A red apple on a wooden table" --seed 123 --steps 4 \
    --blas-threads 8 -W 256 -H 256 -o mx330-flux2.png -v
```

Set `IRIS_CUDA_OFFLOAD=0` and use a different output filename for the
CPU-only comparison. See the [full-image results](#mx330-full-image-results).

### Native Windows versus WSL on the MX330

The same `sm_61` cubin, assembled with the Windows CUDA 12.4 toolkit, ran and
returned the expected value through the CUDA driver API on both Windows and
Ubuntu WSL2. The WSL test used its existing driver interface. A Linux CUDA
compiler and cuBLAS were outside this check.

The probe used the same 64 MiB pinned host buffer and device allocation for
both copy sizes. Values below are the range of two run medians, with OS order
reversed in the second run. They include host call overhead. Each run warmed
up each buffer size and direction before measuring 101 small copies and 15
large copies.

| Pinned CUDA copy | Native Windows | Ubuntu WSL2 |
|---|---:|---:|
| 4 KiB host → device | 15–16 µs | 62–77 µs |
| 4 KiB device → host | 13–14 µs | 44–65 µs |
| 64 MiB host → device | 2.99–3.03 GB/s | 3.02 GB/s |
| 64 MiB device → host | 3.15–3.19 GB/s | 3.11–3.14 GB/s |

This makes WSL2 a reasonable place to prototype large projection offload.
The native latency advantage could matter for frequent small transfers or
synchronization. Compare the same full pipeline and model when deciding whether
to port for speed. Keep the WSL checkpoint on its Linux filesystem to avoid
measuring the Windows mount as part of CUDA overhead. See [Microsoft's WSL
filesystem guidance](https://learn.microsoft.com/en-us/windows/wsl/interop)
and [NVIDIA's WSL CUDA limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

A Windows UCRT64 GCC syntax check on the generic C sources found three
blocking files. `iris_safetensors.c` uses `sys/mman.h`, which needs a read-only
Windows mapping implementation that handles multi-GiB model shards.
`linenoise.c` needs a Windows console implementation or can be omitted from
a first one-shot build. `terminals.c` uses `mkstemps` for a terminal image
preview. A native build also needs compiler and library configuration,
linking, and image regression tests. The syntax check covered generic C
compilation, so it provides no native link or CUDA compatibility result for
the full application.

### First WSL offload implementation

`make cuda-offload` builds the OpenBLAS pipeline with a selective FP32 CUDA
path for mapped BF16 projections in Qwen3 and FLUX.2. It keeps attention,
normalization, and VAE on CPU. The GPU reuses one device workspace and a
pinned host staging buffer of up to 32 MiB. Projections with at least 256 rows
and about 2.15 billion multiply-accumulate operations are eligible if the
workspace fits. This cutoff is provisional. The default workspace limit is
640 MiB. CUDA runtime and cuBLAS allocations use additional device memory.

The laptop's Ubuntu WSL build used CUDA 12.4 and cuBLAS from NVIDIA's WSL packages,
extracted under the user's home directory. The Windows driver supplied the
WSL driver interface. In the build below, adjust `cuda_root` to the CUDA 12
toolkit location. Keep the runtime libraries and the WSL driver interface on
the library path when running the program.

```sh
cuda_root="$HOME/iris-lite-laptop/cuda12-root/usr/local/cuda-12.4"
export LD_LIBRARY_PATH="$cuda_root/lib64:/usr/lib/wsl/lib"
make cuda-offload CUDA_HOME="$cuda_root" NVCC="$cuda_root/bin/nvcc"
```

To exercise the same projection dispatch used in inference with deterministic
synthetic tensors, reuse the offload build's objects:

```sh
g++ -O3 -march=native -DIRIS_BENCH_OFFLOAD debug/bench_laptop_gemm.cpp \
    iris_kernels.o iris_cuda_offload.o -L"$cuda_root/lib64" \
    -lcublas -lcudart -lopenblas -o /tmp/iris-gemm-offload
OPENBLAS_NUM_THREADS=8 /tmp/iris-gemm-offload 5
OPENBLAS_NUM_THREADS=8 IRIS_CUDA_OFFLOAD=0 /tmp/iris-gemm-offload 5
OPENBLAS_NUM_THREADS=8 IRIS_CUDA_OFFLOAD_MIB=64 /tmp/iris-gemm-offload 5
```

| Projection | MX330 in WSL | OpenBLAS in the same binary |
|---|---:|---:|
| Qwen3 gate | 63.7 ms | 286.3 ms |
| FLUX.2 fused input | 299.2 ms | 891.9 ms |
| FLUX.2 fused output | 128.4 ms | 416.9 ms |

These are medians from one run of five calls per shape, with one warmup.
The GPU path includes copies in both directions and widening on the GPU.
The OpenBLAS path includes widening on the CPU and allocating its temporary
FP32 weights. Earlier CPU measurements in this file used a separate benchmark
with preallocated weights and produced different medians. All three modes
passed the numerical checks. The normal GPU run reported 18 projections and
446 MiB peak explicit device workspace. With a 64 MiB limit, all three shapes
took the OpenBLAS fallback and no projection workspace was allocated.

On the workstation, the hybrid build passed the three FLUX.2 image
regressions and the Z-Image smoke test. A separate 256×256 FLUX.2 CLI run on
the RTX 5060 Ti reported 579 CUDA projections and 446 MiB of peak explicit
device workspace. That run verifies end-to-end dispatch; the laptop
measurements above cover standalone projections.

### MX330 full-image results

Measured 2026-11-29 with commit `ba4a548` under Ubuntu WSL2. Each run used
FLUX.2 Klein 4B distilled, 256×256, four steps, seed 123, the prompt
“A red apple on a wooden table”, mmap weights and eight OpenBLAS threads.
The three runs used fresh Iris processes in the order shown. The OS file
cache was left in its normal state.

| Run | Wall time | Text encoding | Denoising | Decode | Peak process RSS | Peak CUDA projection workspace |
|---|---:|---:|---:|---:|---:|---:|
| MX330 offload | 118.24 s | 22.5 s | 83.76 s | 8.6 s | 9.97 GiB | 446 MiB |
| CPU OpenBLAS | 192.42 s | 30.0 s | 147.46 s | 11.4 s | 9.79 GiB | — |
| MX330 offload repeat | 111.59 s | 13.9 s | 86.24 s | 8.4 s | 9.97 GiB | 446 MiB |

Both offload runs completed 579 CUDA projections. The explicit projection
workspace figure excludes CUDA runtime, cuBLAS and other GPU allocations.
RSS includes resident mappings of model files. Offload shortened wall time by
39–42% against the single CPU run. The GPU runs differed most during text
encoding, which is sensitive to model loading and the OS cache.

The two GPU images matched pixel for pixel. CPU and GPU differed by at most one
RGB channel level on the 0–255 scale, with a mean absolute channel difference
of 0.0030.

The repeat spent 65.18 s in single transformer blocks, including 38.66 s
in the two large projections and 20.47 s in CPU attention.

### MX330 denoising profile at 256 and 384 pixels

Measured 2026-11-30 on the laptop under Ubuntu WSL2 with the same checkpoint,
prompt, seed, mmap settings and four steps as the full-image baseline.
The WSL checkout was at `7d979ff`, which has the same inference code as
the previous build at `ba4a548`. Each row is one fresh process, listed
in run order. The OS file cache was left in its normal state.

| Resolution | BLAS threads | Wall | Text encode | Denoise | Decode | Peak process RSS | Peak CUDA workspace | Sampled GPU memory peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256×256 | 8 | 123.75 s | 20.6 s | 89.78 s | 8.4 s | 9.97 GiB | 446 MiB | 493 MiB |
| 384×384 | 8 | 161.79 s | 15.0 s | 121.57 s | 22.3 s | 10.45 GiB | 483.5 MiB | 531 MiB |
| 384×384 | 4 | 136.07 s | 16.2 s | 97.67 s | 18.1 s | 10.61 GiB | 483.5 MiB | 531 MiB |
| 256×256 | 4 | 102.19 s | 13.9 s | 75.34 s | 8.1 s | 9.97 GiB | 446 MiB | 493 MiB |

GPU memory is the maximum device-wide usage reported by `nvidia-smi`
at roughly 500 ms intervals. A Windows-side query during the 384×384
eight-thread run also reported 531 MiB used out of 2,048 MiB. This is a
sampled driver reading and can miss short-lived peaks. All four runs
offloaded 579 projections. For each resolution, the four- and eight-thread
PNGs were byte-identical. The 256×256 PNGs also matched the previous
offload repeat.

| Resolution | BLAS threads | Single-block input projection | Single-block output projection | Single-block CPU attention |
|---|---:|---:|---:|---:|
| 256×256 | 8 | 26.47 s | 13.85 s | 19.46 s |
| 384×384 | 8 | 32.87 s | 15.32 s | 34.81 s |
| 384×384 | 4 | 36.07 s | 14.68 s | 20.49 s |
| 256×256 | 4 | 28.02 s | 12.25 s | 13.68 s |

Four BLAS threads reduced denoising by 16% at 256×256 and 20% at
384×384 in this run. The largest measured change in the single blocks
was CPU attention. Full wall time also includes model-loading variability.

#### CUDA projection timings

A separate scratch build timed the two FLUX.2 Klein 4B single-block
projection shapes with four BLAS threads. Each projection ran 80 times
per image (20 blocks × four steps). Host timing measured total calls and
the memcpy from mapped weights into pinned staging. CUDA events measured
stream intervals for transfers, BF16-to-FP32 widening, and FP32 SGEMM.
Host staging can overlap device work, and event timing adds overhead.
Use the call wall time for totals.

| Resolution | Projection | Call wall | Host weight staging | Activation upload | Weight upload | BF16 widening | FP32 SGEMM | Output readback |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 256×256 | Fused QKV + MLP | 27.74 s | 4.72 s | 0.27 s | 4.46 s | 0.93 s | 15.88 s | 2.51 s |
| 256×256 | Output | 12.37 s | 2.22 s | 1.07 s | 1.97 s | 0.42 s | 6.84 s | 0.30 s |
| 384×384 | Fused QKV + MLP | 35.28 s | 5.29 s | 0.38 s | 4.50 s | 0.94 s | 21.67 s | 3.69 s |
| 384×384 | Output | 14.89 s | 2.04 s | 1.63 s | 1.99 s | 0.42 s | 8.92 s | 0.40 s |

At 384×384, the two projections accounted for about 51 s of the 98 s
uninstrumented denoising run with four BLAS threads. In the scratch
build, SGEMM accounted for about 31 s of those calls, and weight staging
and upload together accounted for about 14 s. BF16 widening took about
1.4 s at either resolution. Test bounded weight retention or overlapping
uploads to address weight movement. A larger improvement would also
need faster matrix multiplication. CPU attention still took 20.5 s in
single blocks at 384×384 with four threads.

The instrumented PNGs matched their uninstrumented counterparts byte
for byte.

#### Double-buffered weight upload on the MX330

Both builds used the same sources at `e09f97b`, CUDA 12.4, and the
384×384, four-thread, four-step workload above. The prototype allocated a
second 32 MiB pinned host buffer for multi-chunk weights. An event after
each copy signaled when the CPU could reuse that buffer. A single CUDA
stream ordered widening and reuse of the existing device staging area.

After one single-buffer warm-up at 384×384 and one denoising step, the
four timed runs ran as fresh processes in the order shown.

| Host staging | Wall | Denoise | Two large single-block projections | Single-block CPU attention | Peak RSS | Sampled GPU memory peak |
|---|---:|---:|---:|---:|---:|---:|
| Single buffer | 128.66 s | 93.78 s | 50.46 s | 17.29 s | 10.28 GiB | 531 MiB |
| Double buffer | 144.20 s | 106.79 s | 49.27 s | 24.60 s | 10.45 GiB | 537 MiB |
| Double buffer | 133.21 s | 97.56 s | 49.15 s | 22.51 s | 10.50 GiB | 531 MiB |
| Single buffer | 143.12 s | 104.72 s | 53.05 s | 21.39 s | 10.50 GiB | 531 MiB |

The double-buffer runs averaged 2.54 s less across the two projections.
The end-to-end and denoising timings overlapped, with variation in CPU
attention larger than the projection savings. All four PNGs matched byte
for byte and reported 579 offloaded projections and a 483.5 MiB peak
device workspace. GPU memory was sampled at roughly 500 ms intervals.

Keep the single-buffer path. The extra pinned buffer and scheduling
complexity yielded a small projection gain and no demonstrated full-image
gain on this workload.

#### Tiled FP32 attention on the MX330

The hybrid build can run FLUX.2 single-block attention on GPU using
batched FP32 matrix multiplies and a softmax over the full key sequence.
It tiles queries to limit the score buffer to 32 MiB and reuses the
workspace already allocated for projections. Queries, keys, and values
come from CPU memory, and the output returns to CPU memory.

The comparison uses the same binary in both modes. Set
`IRIS_CUDA_ATTENTION=0` to keep attention on CPU and
`IRIS_CUDA_ATTENTION=1` to enable offload. Projection offload stays
enabled in both modes. The workload uses the same 384×384 image, prompt,
seed, four steps, and four OpenBLAS threads as the previous comparison.
After a one-step GPU attention warm-up, four fresh processes ran in
CPU, GPU, GPU, CPU order.

| Single-block attention | Wall | Denoise | Single-block attention time | Peak RSS | Sampled GPU memory peak |
|---|---:|---:|---:|---:|---:|
| CPU | 136.50 s | 102.45 s | 20.87 s | 10.49 GiB | 531 MiB |
| MX330 | 121.95 s | 80.54 s | 4.44 s | 10.65 GiB | 531 MiB |
| MX330 | 125.47 s | 81.52 s | 6.40 s | 10.73 GiB | 531 MiB |
| CPU | 139.27 s | 101.38 s | 20.42 s | 10.75 GiB | 531 MiB |

GPU attention reduced average wall time by 10% and denoising by 20%.
The attention timings include host transfers. Each GPU run completed
80 attention calls. All runs offloaded 579 projections and reached
483.5 MiB of explicit device workspace. GPU memory was sampled at roughly
500 ms intervals.

Within each mode the two output PNGs matched byte for byte. Across modes,
72 of 442,368 RGB channel values differed, each by one level out of 255.
All three FLUX.2 regressions passed. A direct attention comparison at
1,088 tokens and 24 heads had a maximum absolute error of `1.2e-7`
against OpenBLAS. The CPU fallback worked with a 32 MiB workspace cap
and with attention offload disabled.

#### Tiled FP32 VAE decode on the MX330

Used FLUX.2 Klein 4B at 512×512, seed 123, four steps, the same apple
prompt, and four OpenBLAS threads. The CPU profile spent 24.7 of 29.0 s
in convolutions. The 31 large 3×3 layers eligible for offload accounted
for 23.5 s. The largest single call, the 256-to-256-channel refinement
at 512×512, took 2.73 s on CPU.

The hybrid decoder uploads the input and weights for each eligible
convolution. It builds im2col tiles on the GPU and uses FP32 cuBLAS.
The convolution reuses the bounded workspace used by denoising.
Smaller convolutions and the other decoder operations stay on CPU.
Set `IRIS_CUDA_VAE=0` to compare with CPU decode in the same build.

For the isolated comparison, all fresh processes decoded the same
saved latent. A GPU warm-up preceded the CPU, GPU, GPU, CPU sequence.
CPU and GPU runs each used four OpenBLAS threads.

| Decode path | Decode | Peak process RSS | Sampled GPU memory peak |
|---|---:|---:|---:|
| CPU | 29.39 s | 2.39 GiB | 47 MiB |
| MX330 | 9.67 s | 2.39 GiB | 599 MiB |
| MX330 | 8.88 s | 2.39 GiB | 599 MiB |
| CPU | 29.56 s | 2.39 GiB | 47 MiB |

Average decode time fell by 69%. Both GPU runs offloaded 31 convolutions
and used 550.3 MiB of shared device workspace. The two PNGs within each
mode matched byte for byte. Across modes, 11 of 786,432 RGB channel
values differed by one level out of 255.

A full 512×512 generation with GPU decode took 146.92 s, including
117.12 s for denoising and 10.5 s for decode. The two CPU-decode baseline
generations took 161.75 s and 164.60 s, with decode times of 32.3 s and
29.0 s respectively. The full GPU-decode run peaked at 599 MiB of
sampled GPU memory, compared with 583 MiB on the earlier CPU-decode
baseline. Each full-generation result came from a single fresh process.
All three FLUX.2 regressions passed, including image-to-image. With a
32 MiB workspace cap, 10 convolutions ran on GPU and two RGB channel
values differed from the CPU baseline by one level.

#### Tiled FP32 joint attention on the MX330

The hybrid path uses the same FP32 attention kernel for double-stream
blocks. The text and image queries occupy consecutive ranges in the
device buffer. K and V use the existing text-first concatenation, and
the results copy back into the separate text and image outputs.

The 512×512 test uses FLUX.2 Klein 4B, seed 123, four steps, the same
apple prompt, and four OpenBLAS threads. Projection, single-block
attention, and VAE offload are enabled in both modes. The first CPU
run used the previous implementation with an added timer. The other
three runs used the new build and the same timer, with joint offload
enabled for both GPU runs and disabled for the last CPU run by
`IRIS_CUDA_JOINT_ATTENTION=0`.

| Joint attention device | Wall | Denoise | Double blocks | Joint attention time | Sampled GPU memory peak |
|---|---:|---:|---:|---:|---:|
| CPU | 159.86 s | 127.94 s | 46.89 s | 20.77 s | 599 MiB |
| MX330 | 138.85 s | 110.35 s | 22.43 s | 2.09 s | 599 MiB |
| MX330 | 138.22 s | 109.54 s | 22.51 s | 2.14 s | 599 MiB |
| CPU | 146.46 s | 115.42 s | 30.70 s | 10.89 s | 599 MiB |

Each run completed 20 joint-attention calls. The GPU runs shortened
average full generation by 14.6 s. CPU joint-attention times varied
by almost 10 s between the two runs, so the ranges are more informative
than the average alone. All four runs used 550.3 MiB peak explicit
device workspace.

The PNGs within each mode matched byte for byte. Across modes, 334
of 786,432 RGB channel values differed by one level out of 255. A
direct comparison with OpenBLAS at 1,536 tokens and 24 heads gave a
maximum absolute error of `1.5e-7`. A 32 MiB cap forced CPU fallback,
as did disabling joint or all CUDA attention. All three FLUX.2
regressions passed.

#### BF16 projection weight caching on the MX330

The prototype retained mapped BF16 weights for the two large FLUX.2
single-block projections. It admitted matrices in forward order until
the configured cache budget or CUDA's reported free memory limited
further allocations. It reserved room for workspace growth and CUDA
overhead, widened cached weights to FP32 on each use, and freed the
cache before VAE decode.

The workload used the same 512×512 apple prompt, seed 123, four steps,
and four OpenBLAS threads as the joint-attention benchmark. Five fresh
processes ran with 0, 512, 1,024, 1,024, and 0 MiB cache budgets in that
order. The first run used the pre-cache hybrid build and the remaining
runs used the prototype.

| Cache budget | Wall | Denoise | Cache used | Cache hits | Upload avoided | Sampled GPU memory peak |
|---|---:|---:|---:|---:|---:|---:|
| 0 MiB | 136.67 s | 104.72 s | 0 MiB | 0 | 0 MiB | 599 MiB |
| 512 MiB | 139.65 s | 108.26 s | 468 MiB | 12 | 1,404 MiB | 1,051 MiB |
| 1,024 MiB | 140.04 s | 107.23 s | 846 MiB | 24 | 2,538 MiB | 1,429 MiB |
| 1,024 MiB | 138.95 s | 108.60 s | 846 MiB | 24 | 2,538 MiB | 1,429 MiB |
| 0 MiB | 138.03 s | 107.02 s | 0 MiB | 0 | 0 MiB | 599 MiB |

All five PNGs matched byte for byte. All runs offloaded 579 projections
and used 550.3 MiB peak explicit workspace apart from the cache. The GPU
memory readings returned to 599 MiB during decode after the cache was
freed. In isolated projections with 1,536 rows, cache hits reduced
median latency from 558 to 466 ms for the fused input and from 236 to
201 ms for the output. Each median used seven alternating streamed
and cached calls. Applied to the nine input hits and 15 output hits
in a 1,024 MiB run, those timings suggest about 1.35 s of savings
before cache overhead and run-to-run variation. The FP32 SGEMM still
ran on every call.

The prototype passed all three FLUX.2 regressions and the cache owner
and workspace fallback checks. Keep the existing per-projection
uploads for this workload.

#### INT8 single-block projections on the MX330

The standalone benchmark used the first single block's real weights and
1,536 rows of activations captured during a 512×512 apple generation.
The prototype prequantized each weight row with a separate FP32 scale.
Each timed INT8 call uploaded those weights and scales, uploaded and
quantized the activations per row, ran cuBLAS GEMM with INT32
accumulation, then rescaled and downloaded the FP32 output. Each
mode had one warm-up and seven timed calls. Weight preparation and
workspace allocation were outside the timed calls.

| Projection | BF16 upload + FP32 GEMM | INT8 full projection | FP32 / INT8 explicit workspace |
|---|---:|---:|---:|
| Fused QKV + MLP, 3072 → 27648 | 513.7 ms | 262.9 ms | 536.0 / 265.6 MiB |
| Output, 12288 → 3072 | 240.4 ms | 128.2 ms | 266.0 / 144.0 MiB |

Relative L2 error against the FP32 outputs ranged from 1.11% to 2.18%
across the five fused components and was 3.23% for the output projection.
The sidecar for all 40 single-block matrices took 17 s to prepare and
occupied 2,342.4 MiB. The hybrid prototype uses it for those projections
and reads the existing checkpoint for the rest of the model.

The full comparison used FLUX.2 Klein 4B, 512×512, four steps, and four
OpenBLAS threads, with one run per mode per prompt. Order was FP32 then
INT8 for apple and city, and INT8 then FP32 for portrait.

| Prompt and seed | FP32 wall | INT8 wall | FP32 / INT8 denoising | Mean absolute RGB difference |
|---|---:|---:|---:|---:|
| Apple, 123 | 135.43 s | 108.31 s | 104.93 / 83.06 s | 6.09 / 255 |
| Violin maker, 914 | 142.26 s | 105.86 s | 105.74 / 74.77 s | 6.79 / 255 |
| Rainy city, 56 | 145.53 s | 108.79 s | 113.94 / 74.15 s | 8.64 / 255 |

INT8 reduced average wall time by 24%. Each INT8 run used that path for
160 projections and used the FP32 CUDA path for 419. Both modes reached
599 MiB peak sampled GPU memory and 550.3 MiB peak explicit shared
workspace. The side-by-side images retain the main subjects and
composition. Fine textures and reflections differ, with both city
images rendering the requested OPEN sign. All three FLUX.2
regressions passed, including image-to-image.

The repo's `iris-quantize` tool packed the same 40 matrices in 24 s on
the laptop. Its sidecar carries the identity of the source files. The repo
build used all 160 INT8 projections and reproduced the pilot's apple
PNG byte for byte. It passed all three FLUX.2 regressions and selected
the FP32 path when given the older pilot sidecar without source identity.

#### INT8 double-block MLP projections on the MX330

`iris-quantize --double-mlp` packs the image and text feed-forward
weights in the double blocks alongside the single-block matrices.
The loader uses the relevant rows of the fused gate and up tensors
and their FP32 scales. The attention projections use the same path
in both modes.

The expanded sidecar packed 60 matrices in 28 s on the laptop and used
3.11 GiB of disk space. The single-block sidecar uses 2.29 GiB.
The 512×512 comparison used four steps and four OpenBLAS threads with
one run per mode per prompt. Order was single, expanded for apple
and expanded, single for the portrait.

| Prompt and seed | Single-block INT8 | Expanded INT8 | Double-block time, single / expanded | Mean absolute RGB difference |
|---|---:|---:|---:|---:|
| Apple, 123 | 104.36 s | 92.97 s | 23.34 / 18.89 s | 6.99 / 255 |
| Violin maker, 914 | 100.38 s | 92.13 s | 24.54 / 15.22 s | 12.07 / 255 |

The expanded sidecar reduced average wall time by 9.6% and average
double-block time by 28.8%. It offloaded 280 INT8 projections per image
versus 160 with the single-block sidecar. All four runs used a 599 MiB
sampled GPU memory peak. Peak process RSS was 8.22–8.23 GiB with the
expanded sidecar, compared with 8.83–9.02 GiB with single-block INT8.
Composition was similar in both pairs, with changes in texture and the
portrait subject's hand and grip. All three FLUX.2 regressions passed.
With the earlier single-block sidecar, the new build reproduced the
previous INT8 portrait byte for byte.

#### Chained FP32 double-block MLPs on the MX330

The prototype uploads each normalized input once, projects into the
combined gate and up activations, computes SwiGLU on the GPU, then
feeds that result directly into the down projection. It uses the
original mapped BF16 weights and FP32 GEMMs. It streams the same
weight bytes as the separate-projection path.

At 512×512, chaining avoids about 3.52 GiB of intermediate transfers
across the 40 image and text MLP calls in a four-step generation.
We compared both paths using the same instrumented build, four
OpenBLAS threads, and INT8 disabled. The apple pair ran separate
then chained. The portrait pair ran chained then separate.

| Prompt and seed | Separate wall | Chained wall | MLP time, separate / chained | Sampled GPU memory peak |
|---|---:|---:|---:|---:|
| Apple, 123 | 131.53 s | 130.36 s | 13.05 / 14.17 s | 599 MiB |
| Violin maker, 914 | 133.81 s | 131.99 s | 15.53 / 11.04 s | 599 MiB |

Median MLP call times fell by 9–12% across the two streams. Individual
multi-second calls in both modes affected the cumulative timings.
Full generation saved 1.17 s and 1.82 s in the two pairs. All four
runs peaked at 550.3 MiB of explicit device workspace.

The PNGs differed by one level out of 255 in 194 RGB channel values
for apple and 1,153 for the portrait, out of 786,432 values per image.
All three FLUX.2 regressions passed. Keep the separate-projection path
on the MX330.

#### FP32 single-block activations on the MX330

The hybrid prototype keeps the fused projection output on the GPU through
Q/K normalization, rotary embeddings, tiled attention, SwiGLU, and the
output projection. It streams both original BF16 weight matrices and
widens them to FP32 for cuBLAS. AdaLN and the final gated residual use
the existing CPU kernels. The two projections and attention share one
workspace, reusing the input projection's weight storage after the GEMM.

The isolated comparison captured the input of the first single block in
step one of the 512×512 apple run, seed 123. Each call started from the
same 1,536 × 3,072 hidden state and included the entire block, weight
uploads, and readback. After one warm-up per mode, ten paired rounds
alternated execution order. Four OpenBLAS threads were used with INT8
disabled.

| Complete block latency | Existing hybrid | GPU-resident intermediates |
|---|---:|---:|
| Median | 900.1 ms | 745.8 ms |
| Min–max | 878.5–926.5 ms | 724.8–787.6 ms |

Every pair favored GPU-resident intermediates. The median paired saving
was 144.0 ms (range 115.4–181.9 ms). All 4,718,592 FP32 outputs were
finite. Relative L2 error was 8.88e-8, RMS error was 5.70e-6, and the
maximum absolute difference was 4.88e-4.

The same build then generated each four-step image in two fresh
processes, baseline first for apple and GPU-resident intermediates
first for the violin-maker portrait. The new path ran all 80 single
blocks per image.

| 512×512 apple, seed 123 | Existing hybrid | GPU-resident intermediates |
|---|---:|---:|
| Wall time | 131.99 s | 120.37 s |
| Denoising | 107.20 s | 90.16 s |
| Single blocks | 82.62 s | 68.25 s |
| Peak explicit device workspace | 550.3 MiB | 608.0 MiB |
| Peak sampled GPU memory | 599 MiB | 655 MiB |

Across the 80 blocks, time fell by 14.38 s. Whole-image wall time
fell by 11.62 s (8.8%) in this pair. The baseline PNG matched the
previous apple baseline byte for byte. Across modes, 286 of 786,432
RGB values changed, each by one level out of 255.

| 512×512 violin maker, seed 914 | Existing hybrid | GPU-resident intermediates |
|---|---:|---:|
| Wall time | 147.53 s | 125.94 s |
| Denoising | 119.94 s | 94.51 s |
| Single blocks | 92.45 s | 69.57 s |
| Peak explicit device workspace | 550.3 MiB | 608.0 MiB |
| Peak sampled GPU memory | 599 MiB | 655 MiB |

Wall time fell by 21.59 s (14.6%) in the portrait pair. The baseline
was slower than the previous portrait baseline (133.81 s), so treat
these wall times as paired observations. Across modes, 954 of 786,432
RGB values changed, each by one level out of 255. GPU memory was
sampled every 200 ms. All three FLUX.2 regressions passed with the
prototype enabled, including image-to-image.

With the 512×512 apple prompt and a 580 MiB workspace cap, all single
blocks used the separate operations. The run still offloaded 579
projections and 80 single-block attention calls, peaked at 550.3 MiB
of explicit workspace, and produced a PNG identical to the baseline.

The repo build selected the path for all 80 single blocks by default
and reproduced the prototype PNG byte for byte. It also reproduced
the baseline at 580 MiB and passed all three FLUX.2 regressions.
The INT8 sidecar and both CUDA attention controls passed smoke tests.

#### Qwen3 padding and exact embedding reuse on the MX330

The hybrid baseline used FLUX.2 Klein 4B, 512×512, four steps,
and four OpenBLAS threads at revision `5fe9e3d`. The two encoder
inputs were the apple prompt and a detailed violin-workshop prompt.
Including the chat template, they contained 19 and 211 tokens. Both
ran through 27 Qwen3 layers and produced 512 × 7,680 FP32 embeddings.

The encoder profile used fresh processes sharing the OS page cache.
Projection time includes CPU and GPU matrix multiplies, weight
conversion or upload, and activation transfers. Attention time covers
the CPU score multiplication, masking, softmax, and value multiplication.
Layer lookup time excludes faults or reads that occur later during a
projection. The first run of the session spent 720 ms in layer lookup
and 13.81 s in projections. Later runs were faster and still varied.

| Prompt | Baseline attention, median | Omit padded attention keys, median |
|---|---:|---:|
| Apple, 19 tokens | 2.15 s | 0.16 s |
| Violin workshop, 211 tokens | 1.68 s | 0.94 s |

The prototype still computes every query row, including the padding
rows consumed by the FLUX.2 denoiser. The embeddings matched byte for
byte in all three pairs per prompt. Matrix projections remained the
largest part of the encoder. On the fresh apple image run they took
10.00 s of the 12.81 s encoder forward pass, while the attention core
took 1.85 s.

A second prototype also skips the key and value projections, key
normalization, and key rotary embedding for masked trailing rows.
Three pairs per prompt alternated execution order. All six pairs
produced byte-identical embeddings.

| Prompt | Baseline forward, median | Trimmed forward, median | Median paired saving |
|---|---:|---:|---:|
| Apple, 19 tokens | 14.30 s | 10.66 s | 2.82 s |
| Violin workshop, 211 tokens | 13.77 s | 12.22 s | 2.03 s |

Paired savings ranged from 2.18 to 4.91 s for apple and from 1.51 to
2.84 s for the workshop. The medians use the difference within each
pair. The first apple baseline had higher weight lookup time than
the other five baselines.
All three FLUX.2 regressions passed with the second prototype, including
image-to-image.

The fresh FP32 apple run saved its complete embedding tensor as a
15 MiB raw float file. A second fresh process used that file via
`-e` with the same seed and schedule. It produced a byte-identical
PNG. Qwen3 load and encoding took 1.1 s and 12.8 s respectively in
the fresh run. The file loaded in under 0.1 s. Total wall time was
126.94 s with encoding and 104.94 s with reuse. Denoising varied by
8.98 s between the two runs, so the text stage is the direct measure
of the savings from reuse.

| Apple, seed 123 | Wall | Denoising | Decode | Peak RSS | Sampled GPU peak |
|---|---:|---:|---:|---:|---:|
| FP32, fresh prompt | 126.94 s | 99.80 s | 11.1 s | 10.60 GiB | 655 MiB |
| FP32, embedding file | 104.94 s | 90.82 s | 12.2 s | 10.83 GiB | 655 MiB |
| Expanded INT8, fresh prompt | 105.07 s | 72.08 s | 12.0 s | 7.68 GiB | 599 MiB |

The expanded INT8 run is a same-build baseline. It used the existing
sidecar for 280 transformer projections and changed the generated
pixels. Neither padding prototype was used for these three image runs.

The scratch builds, scripts, raw timings, embeddings, and images are in
`~/iris-lite-laptop/flux2-qwen3.eTWVhC`.

#### Qwen3 projection profile on the MX330

The scratch build at revision `660215c` profiled the integrated padding
path with the same 19-token apple and 211-token workshop prompts, four
OpenBLAS threads, and the original BF16 checkpoint. Each process stopped
after exporting the FP32 embeddings. After one uninstrumented control
per prompt, four instrumented runs used long, short, short, long order.
The controls ran without CUDA events and had encoder times of 13.9 s and
12.6 s. Instrumented runs took 8.8–10.7 s to encode, so the two early
controls cannot isolate the cost of the instrumentation.

Each encode ran 135 CUDA projections and 54 CPU projections across
27 layers. The CPU projections were the key and value matrices. All six
exports matched the corresponding pre-optimization embedding file byte
for byte. The profiled processes reached 199 MiB sampled GPU memory and
151.0 MiB of explicit device workspace.

| Component across one encode | Median across four runs |
|---|---:|
| CUDA projection wall time | 7.18 s |
| Device FP32 GEMMs | 3.66 s |
| Copy mapped BF16 weights into pinned host staging | 0.73 s |
| Upload BF16 weights | 1.71 s |
| Widen weights on the GPU | 0.36 s |
| Upload input activations | 0.42 s |
| Read back output activations | 0.63 s |
| CPU BF16-to-FP32 conversion | 0.55 s |
| CPU GEMMs | 0.23 s |
| CPU SwiGLU | 0.13 s |

CUDA events measured elapsed time between queued operations. Host
timers measured staging, CPU work, and synchronized projection wall
time. Host submission and device work can overlap, so the component
times are estimates and should not be summed to reconstruct wall time.

Across the 27 MLPs, the transfers that chaining could remove were
the second copy of the input, both gate and up outputs, and the upload
of the SwiGLU result. That is about 1.63 GiB and an estimated
0.62–0.70 s of transfer time per encode. CPU SwiGLU took another
0.10–0.14 s and chaining would still need to compute it on the GPU.
This estimate supports leaving the MLP on the separate-projection
path. For a transfer experiment, measure whether uploading the next
whole weight matrix can overlap the current GEMM. The earlier
double-buffered trial overlapped chunks within one matrix.

The scratch build, instrumentation, logs, embeddings, and summary
script are in `~/iris-lite-laptop/flux2-qwen3-projections.GN3l3w`.

#### Prefetching the next single-block projection on the MX330

The scratch build kept the existing FP32 single-block computation and
streamed the original BF16 weight matrices. The prefetch variant used a
second CUDA stream to copy the entire 72 MiB output-projection matrix
while the fused input GEMM was in flight. It widened the prefetched
matrix in the existing FP32 workspace after attention. The benchmark
also tested a single full-size copy on the compute stream to measure
the effect of using a larger transfer.

The isolated comparison used the first single block's real inputs from
step one of a 512×512 apple run. Each mode used the same weights and
activations. After one warm-up per mode, nine paired rounds rotated
execution order. All 30 output tensors matched byte for byte.

| Output-weight upload | Median block time | Min–max |
|---|---:|---:|
| Existing chunked upload | 733.57 ms | 707.35–793.02 ms |
| Full matrix on the compute stream | 747.72 ms | 697.64–2,975.00 ms |
| Full matrix on a separate stream | 735.51 ms | 680.16–763.69 ms |

Prefetch saved a median 16.21 ms within paired rounds against the
existing path. Paired changes ranged from 42.08 ms slower to 38.36 ms
faster. CUDA event intervals placed a median 24.85 ms copy inside the
393.70 ms input GEMM interval. The corresponding full copy on the
compute stream started after that GEMM.

Two fresh processes generated the same 512×512 apple image with seed
123, four steps, four OpenBLAS threads, and identical precomputed FP32
prompt embeddings. The baseline ran first. Both used a 768 MiB
workspace cap. The prefetch run used the second stream for all 80
single blocks.

| Metric | Existing chunked upload | Prefetch |
|---|---:|---:|
| Wall time | 105.50 s | 103.93 s |
| Denoising | 91.97 s | 90.34 s |
| Single blocks | 70.34 s | 68.39 s |
| Peak explicit device workspace | 608.0 MiB | 680.0 MiB |
| Peak sampled GPU memory | 655 MiB | 727 MiB |
| Additional pinned host staging | 0 MiB | 72 MiB |

Both PNGs matched byte for byte. The measured wall saving was 1.57 s
(1.5%) in this pair. Keep the existing chunked upload on the MX330
for this workload.

The scratch build, scripts, source changes, and logs are in
`~/iris-lite-laptop/flux2-prefetch.QLYp5W`.

#### Chained FP32 VAE residual blocks on the MX330

The scratch build kept the inputs and intermediates of the two
128-channel, same-channel residual blocks at 512×512 on the GPU
through both GroupNorm and SiLU stages, both tiled convolutions,
and the residual add. It used the original FP32 VAE weights and
avoided 512 MiB of intermediate host–device transfers across the
two blocks. The channel-changing block used its existing path.

Four pairs of fresh processes decoded the same saved apple latent used
in the tiled VAE experiment, with four OpenBLAS threads and an 896 MiB
workspace cap. The two modes each had a warm-up, and timed pairs
alternated execution order.

| Metric | Separate convolutions | Chained residual blocks |
|---|---:|---:|
| Median time in the two measured blocks | 1.342 s | 0.915 s |
| Median full decode | 11.024 s | 10.391 s |
| Peak sampled GPU memory | 599 MiB | 599 MiB |

The median paired saving was 0.426 s across the two blocks and
0.633 s for the full decode. Full-decode differences ranged from
0.453 s slower to 1.769 s faster. Both modes offloaded 31 convolutions
and peaked at 550.3 MiB explicit workspace. Their PNGs differed in
nine of 786,432 RGB channel values, each by one level out of 255.
At 380 MiB the prototype fell back to the separate blocks and
matched the baseline with the same cap byte for byte.

Keep the current convolution offload. The scratch build, source,
scripts, and images are in `~/iris-lite-laptop/flux2-vae-residual.cKRk75`.

#### Two, three, and four denoising steps on the MX330

The comparison used distilled FLUX.2 Klein 4B at 512×512 and four
OpenBLAS threads with the default shifted schedule. Iris calculates
a new timestep grid for each step count. The test held the prompt,
seed, checkpoint, and precision fixed within each comparison.
Each run started a fresh process and loaded the same precomputed FP32
embeddings for its prompt, so the timings exclude Qwen3 encoding.

The expanded INT8 sidecar was tested on a rainy bookshop with an
`OPEN` sign (seed 56), a violin maker (914), and a still life with
left–center–right placement and an exact lemon count (123). The
bookshop prompt was also tested in FP32. Each condition ran once.
The run order varied by prompt, and the FP32 bookshop ran in reverse
order from its INT8 counterpart. Verbose logs confirmed the expected
projection counts for every completed run.

| Prompt and precision | 4 steps wall / denoise | 3 steps wall / denoise | 2 steps wall / denoise |
|---|---:|---:|---:|
| Bookshop, FP32 | 103.94 / 92.47 s | 80.02 / 68.42 s | 64.77 / 50.92 s |
| Bookshop, expanded INT8 | 76.05 / 65.94 s | 59.72 / 46.00 s | 42.37 / 31.34 s |
| Violin maker, expanded INT8 | 76.15 / 64.50 s | 63.20 / 52.37 s | 43.34 / 32.26 s |
| Still life, expanded INT8 | 74.18 / 60.42 s | 57.26 / 46.38 s | 47.26 / 32.47 s |

Across the three INT8 prompts, mean wall time fell from 75.46 s
to 60.06 s (20.4%) at three steps and to 44.32 s (41.3%) at two.
The FP32 bookshop run saved 23.92 s and 39.17 s. Peak sampled GPU
memory was 599 MiB for every INT8 run and 655 MiB for every FP32 run.
Peak RSS ranged from 7.88 to 8.24 GiB in INT8 and from 10.08 to
10.94 GiB in FP32, with no consistent decrease at fewer steps.
GPU memory was sampled every 200 ms.

All six bookshop outputs rendered `OPEN` legibly. Doorway details,
neon edges, and reflections changed with the step count. The portrait
kept the subject and setting, with changes to framing and hand
placement and softer fine detail at two steps. The still life kept
the requested object placements at all counts. All three still lifes
showed one lemon when the prompt requested two. The shorter runs
changed fabric folds, fruit texture, and shadows. Visual review is
limited to one seed per prompt. Three steps is a candidate for faster
generation on this sample, and two is a candidate for previews.

The original PNGs, labeled comparison sheet, full prompts, run script,
and timing and GPU logs are in `~/iris-lite-laptop/flux2-fewer-steps.oi2vJ5`.

#### Four-step FLUX.2 GGUF on the MX330

The comparison used Iris Lite `eeb6a7e` with its expanded INT8
sidecar and a local CUDA 12.4 build of `stable-diffusion.cpp`
`da1c031` for `sm_61`. The external build used the community
FLUX.2 Klein 4B Q6_K and Q4_K_M transformer files with the original
Qwen3 safetensor shards and VAE already used by Iris Lite.

Each condition used a fresh process, four CPU threads, four Euler
steps with the FLUX.2 scheduler, and a 512×512 output. The bookshop
and violin-maker prompts and seeds match the fewer-steps benchmark.
Each run encoded its own prompt. The external runtime used its CPU
RNG, so a shared seed does not guarantee shared initial noise across
engines. The two GGUF variants used the same settings within that
runtime.

`stable-diffusion.cpp` used CUDA for the encoder, denoiser and VAE,
memory-mapped storage with parameters streamed from disk, and caps
of 1.65 GiB of managed GPU memory and 8 GiB of managed host memory.
A 512×512 trial rejected untiled VAE decode and automatically
retried with tiles. The timed GGUF runs requested 256×256 decoder
tiles from the start. GPU memory was sampled at 200 ms intervals.

| Prompt and runtime | Wall | Encode | Denoise | Decode | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Bookshop, Iris Lite expanded INT8 | 94.99 s | 16.0 s | 67.84 s | 9.1 s | 7.93 GiB | 599 MiB |
| Bookshop, sd.cpp Q6_K | 77.24 s | 11.49 s | 43.88 s | 15.21 s | 6.32 GiB | 1,155 MiB |
| Bookshop, sd.cpp Q4_K_M | 70.76 s | 10.71 s | 37.71 s | 15.05 s | 6.32 GiB | 1,161 MiB |
| Violin maker, Iris Lite expanded INT8 | 94.26 s | 13.9 s | 63.75 s | 13.1 s | 7.73 GiB | 599 MiB |
| Violin maker, sd.cpp Q6_K | 77.97 s | 11.59 s | 43.63 s | 15.12 s | 5.75 GiB | 1,153 MiB |
| Violin maker, sd.cpp Q4_K_M | 72.01 s | 10.89 s | 38.29 s | 15.20 s | 6.31 GiB | 1,161 MiB |

Across the two prompts, Q6_K shortened wall time by 18.0% and Q4_K_M
by 24.6% compared with Iris Lite expanded INT8. Within sd.cpp, Q4_K_M
shortened denoising by 13.2% compared with Q6_K. Both GGUF variants used
less host RSS and about 1.9× the sampled GPU memory of Iris Lite.
The GGUF graph split the denoiser into 27 segments and reported
2,186 MiB (Q4_K_M) or 3,092 MiB (Q6_K) of weight uploads for its
first graph evaluation.

All three bookshop outputs rendered `OPEN` legibly. The GGUF
variants kept similar compositions within sd.cpp, with changes in
neon lettering, reflections, violin geometry, and hand positions.
This is a visual comparison of two prompts with one seed each.
The runtime comparison also includes differences in kernels,
segmentation, encoding, and decoder tiling.

A separate Q4_K_M bookshop test used a 0.60 GiB managed GPU budget.
The all-CUDA configuration stopped during Qwen3 prompt encoding.
Moving the encoder to the CPU let the run finish with CUDA denoising
and tiled decode. Wall time was 118.25 s (49.68 s encode, 39.20 s
denoise, 14.98 s decode). Peak RSS was 7.81 GiB and sampled GPU
memory still reached 1,079 MiB. The managed budget and sampled device
memory measure different quantities.

The PNGs, comparison sheet, commands, and raw logs are in
`~/iris-lite-laptop/flux2-gguf.SINNux`.

#### Fixed-precision VRAM controls on the MX330

The follow-up used Iris Lite `f80b94e`, sd.cpp `da1c031`, and the same
512×512 bookshop prompt, seed 56, and four Euler steps. Each run started
a new process. Physical GPU memory was sampled every 200 ms and matched
to the runtime's phase logs. The managed caps in sd.cpp and the cache
budgets in Iris Lite describe different allocations.

**sd.cpp Q4_K_M.** The Qwen3 encoder, denoiser and tiled VAE computed
on CUDA in every run. The same model files, seed, host budget of 8 GiB,
and mmap settings were used throughout. With disk-backed parameters,
the managed GPU cap was tested in the order 0.85, 1.65, 1.65, and
0.85 GiB. Every run used 27 denoiser segments and uploaded 2,186 MiB
for the first graph evaluation. A separate control requested CUDA
residency for denoiser parameters and kept the encoder and VAE
parameters disk-backed. The denoiser still executed in segments.

| Parameter placement and managed GPU cap | Denoise, individual runs | Wall, individual runs | Peak VRAM, denoise / full run |
|---|---:|---:|---:|
| Disk, 0.85 GiB | 38.90 / 41.47 s | 68.77 / 69.37 s | 1,009 / 1,079 MiB |
| Disk, 1.65 GiB | 41.16 / 41.19 s | 68.42 / 68.84 s | 1,161 / 1,161 MiB |
| CUDA denoiser parameters, 0.85 GiB | 38.42 s | 77.55 s | 1,021 / 1,117 MiB |
| CUDA denoiser parameters, 1.65 GiB | 37.01 / 38.75 s | 64.53 / 74.11 s | 1,161 / 1,405 MiB |

Increasing the cap with disk-backed weights raised peak denoising
VRAM by 152 MiB, with mean denoising times of 40.19 s and 41.18 s for
the lower and higher caps. At 1.65 GiB, the CUDA placement request
saved 3.30 s of denoising on average. Peak denoising VRAM stayed at
1,161 MiB, and the higher overall peak occurred during VAE decode.
Median sampled GPU utilization during denoising rose from 81–86%
with disk-backed weights to about 95% with the CUDA placement request
at the same cap.
Prompt encoding varied across runs, so the repeat supports a
denoising gain more clearly than a wall-time gain. All seven outputs
had identical pixels.

**Iris Lite expanded INT8.** A scratch build retained the packed INT8
weights and per-row scales for eligible projections across steps. The
cap applied to separate allocations and the 640 MiB shared CUDA
workspace cap stayed fixed. Runs requested 0, 512, 1,024, 1,024, 512,
and 0 MiB of cache in order. Each used the same saved FP32 prompt
embedding and the same INT8 projections as the uncached build. The
cache was freed before VAE decode. Iris Lite wall times here start
from the saved embeddings. Use denoising times for the cross-engine
comparison.

| INT8 cache cap | Denoise, two runs | Wall, two runs | Peak VRAM, denoise / full run | Retained weights | Uploads skipped per image |
|---|---:|---:|---:|---:|---:|
| 0 MiB | 64.18 / 64.33 s | 77.06 / 77.00 s | 313 / 599 MiB | 0 MiB | 0 MiB |
| 512 MiB | 63.79 / 63.62 s | 76.51 / 76.41 s | 817 / 817 MiB | 486.49 MiB | 1,459.48 MiB |
| 1,024 MiB | 65.17 / 64.20 s | 77.88 / 77.18 s | 1,191 / 1,191 MiB | 846.83 MiB | 2,540.50 MiB |

All six runs used 280 INT8 projections and reproduced the reference
PNG byte for byte. The smaller cache saved an average of 0.55 s of
denoising and 0.57 s of wall time for 504 MiB of additional denoising
VRAM. The larger cache reached the physical-memory guard and avoided
2.48 GiB of uploads. It took 0.43 s longer to denoise on average.
Time inside the INT8 offload calls fell from 38.42 s without the cache
to 37.22 s and 37.63 s with the two cache caps, respectively. Peak
sampled VAE memory was 599 MiB in every mode.

**Shared BF16 checkpoint.** The Diffusers safetensor initially triggered
FLUX.1 detection in sd.cpp. A scratch conversion reversed the Diffusers
tensor mapping to rename tensors, concatenate Q/K/V rows, and restore
the final modulation row order. It copied all 7,751,089,152 payload
bytes as BF16. [Diffusers FLUX.2 tensor mapping](https://github.com/huggingface/diffusers/blob/main/scripts/convert_flux2_to_diffusers.py)

sd.cpp used the resulting file with the same disk-backed,
1.65 GiB setup as its Q4_K_M control. Iris Lite used the original file,
its BF16-storage/FP32-compute hybrid path, and the saved embedding.
Each condition ran once. The stored weights match across engines, and
the engines choose their own compute kernels and placement.

sd.cpp used 27 segments with either checkpoint. The first graph
evaluation uploaded 8,310 MiB with BF16 and 2,186 MiB with Q4_K_M.
Denoising fell from 95.43 s with BF16 to 41.18 s on average with
Q4_K_M, a 57% reduction at the same managed cap.

| Engine using the original BF16 weights | Denoise | Wall | Peak VRAM, denoise | Peak RSS |
|---|---:|---:|---:|---:|
| Iris Lite, saved prompt embeddings | 98.36 s | 112.47 s | 655 MiB | 10.63 GiB |
| sd.cpp, CUDA prompt encoding | 95.43 s | 126.34 s | 1,255 MiB | 8.25 GiB |

The denoising gap was 2.93 s with the same BF16 weights and 23.07 s
between Iris Lite expanded INT8 and disk-backed sd.cpp Q4_K_M at
1.65 GiB. The larger gain in the tests came from the quantized
checkpoint and its execution path. The measurements combine the effects
of lower transfer volumes and different kernels. They cover one prompt
and one seed, with one run per engine for the shared checkpoint.

Images, commands, scripts, phase timings, and GPU samples are in
`~/iris-lite-laptop/flux2-vram-control.0ceUr3`.

#### Full-size 4-bit MLP projection on the MX330

This microbenchmark used the first single block's complete MLP gate
and up projection, 3,072 → 18,432, with 1,536 captured activation rows
from the 512×512 apple run. The weights matched the original BF16
checkpoint byte for byte. The INT8 baseline used the existing expanded
sidecar and cuBLAS path from Iris Lite `75f618e`. The timed split gave
identical output to the production routine. The FP32 reference also
matched the corresponding gate and up outputs from the original fused
FP32 projection byte for byte.

The scratch harness compared two streamed 4-bit paths. One used
symmetric groups of 64 weights with FP16 scales, unpacked them to
row-scaled INT8 on CUDA, and used the Iris Lite GEMM. The other used
the Q4_K CUDA matrix multiply from the ggml build bundled with sd.cpp
`da1c031`, compiled for `sm_61`. The harness packed all Q4_K weights
from the same BF16 values. [ggml CUDA quantized matmul](https://github.com/ggml-org/ggml/blob/5db9ef67837ac4595b7d1470ef8070bf6c69b0f3/src/ggml-cuda/mmq.cu)

Each mode ran in three fresh processes with two warm-ups and nine timed
calls per process. Each timed call uploaded the weights and activations
and downloaded the FP32 output. Allocation and offline packing were
outside the timed interval. Native device phases used CUDA events.
Q4_K compute used elapsed time for the synchronized CUDA graph call.
The table gives pooled medians. Compute includes activation quantization,
any weight unpack, matrix multiply, and output rescaling. Explicit
memory for Q4_K covers the graph tensors. Sampled peaks also capture
backend allocations and the CUDA context.

| Weights and execution | Wall | Host weight staging | Weight upload | Compute | Output download | Weight payload | Explicit / sampled peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Iris Lite INT8 | 179.75 ms | 6.95 ms | 18.77 ms | 106.93 ms | 39.49 ms | 54.07 MiB | 184.58 / 233 MiB |
| 4-bit groups of 64, unpack to INT8 | 168.25 ms | 3.38 ms | 9.98 ms | 110.06 ms | 39.28 ms | 28.76 MiB | 213.26 / 261 MiB |
| Direct Q4_K | 161.02 ms | 3.61 ms | 10.51 ms | 100.05 ms | 39.91 ms | 30.38 MiB | 156.38 / 211 MiB |

INT8 process medians were 179.46, 199.05, and 179.29 ms. The slower
process saw several spikes in pageable activation transfers while GEMM
and weight-upload times stayed similar. Q4_K process medians were
161.10, 161.25, and 160.57 ms. In the pooled comparison, direct Q4_K
saved 10.4% of wall time and cut the weight payload by 43.8%. The
unpack path spent about 3.05 ms expanding weights and used 28 MiB more
sampled VRAM than INT8.

| Weights and execution | Gate relative L2 | Up relative L2 | SwiGLU output relative L2 |
|---|---:|---:|---:|
| Iris Lite INT8 | 1.98% | 2.18% | 5.71% |
| 4-bit groups of 64, unpack to INT8 | 8.21% | 9.10% | 16.40% |
| Direct Q4_K | 5.28% | 5.87% | 10.27% |

Errors use the same Iris Lite FP32 projection as reference and include
the effect of each kernel's activation quantization. These are local
numerical errors from one projection and one activation capture. A
mixed-precision experiment would also need whole-image quality and
timing, including the cost of splitting or fusing the QKV and MLP work.

The standalone harness, tensor slices, timings, and GPU samples are in
`~/iris-lite-laptop/flux2-4bit-mlp.4qNpnN`.

#### Chained INT8 single-block SwiGLU on the MX330

The scratch build at `6fd663a` kept the existing expanded INT8 sidecar,
activation quantization, and fused QKV and MLP GEMM. A CUDA epilogue
dequantized Q, K, and V and applied the CPU's SwiGLU approximation to
the gate and up outputs. It packed Q, K, V, and the gated MLP result
into the GEMM input workspace after those buffers were idle. The
remainder of the block used the existing path. At 512×512 this reduces
the fused projection download from 162 MiB to 108 MiB. The compact
output moves the accumulator offset by 4.5 MiB for this shape.

The tests used four Euler steps, saved prompt embeddings, and four
OpenBLAS threads at 512×512. Each run started a new process. The
bookshop prompt ran baseline, chained, chained, baseline. The
violin-maker prompt ran chained then baseline. Physical GPU memory
was sampled at 200 ms intervals. Wall times start from saved embeddings.

| Prompt | Baseline denoising | Chained denoising | Baseline wall | Chained wall |
|---|---:|---:|---:|---:|
| Bookshop, seed 56, first pair | 65.84 s | 59.71 s | 78.62 s | 71.31 s |
| Bookshop, seed 56, second pair | 62.37 s | 59.99 s | 75.16 s | 72.33 s |
| Violin maker, seed 914 | 63.22 s | 59.57 s | 75.62 s | 72.60 s |

Each chained run applied the CUDA epilogue to all 80 single-block
input projections and avoided downloading 4,320 MiB of activations.
All runs used 280 INT8 projections. Sampled denoising VRAM peaked at
313 MiB in the baseline and 319 MiB with chaining. Peak whole-run
VRAM was 599 MiB in both modes. The explicit shared workspace peaked
at 550.3 MiB. The two bookshop baseline runs produced identical PNGs,
and the two chained runs also matched each other.

Average denoising time fell by 4.05 s (6.3%). On the captured first
single-block projection, Q, K, and V matched exactly. The gated MLP
output differed by `5.98e-8` relative L2 from the CPU path, with a
maximum absolute difference of `3.81e-6`. The small local differences
propagated through denoising. Mean absolute RGB differences in the
final images were 5.57/255 for the bookshop and 13.56/255 for the
violin maker. The bookshop retained its legible OPEN sign and the
portrait retained its composition, with changes to hands, violin
geometry, and workshop details. These comparisons cover two prompts
with one seed each.

Scripts, logs, GPU samples, and paired images are in
`~/iris-lite-laptop/flux2-int8-swiglu.mYGTdZ`.

#### GPU-resident quantized single blocks on the MX330

The scratch build at `496ff0b` kept the intermediate activations of each single
block on CUDA through the output projection. It used the existing INT8
activation quantizer, streamed weight uploads, and integer GEMMs,
along with the Q/K normalization, rotary embeddings and tiled attention
kernels from the resident FP32 block. The INT8 projection result was
rescaled and the SwiGLU result was packed on the GPU. The CPU still
applied the input AdaLN and final gated residual. Weight formats were
selected at the projection boundaries.

The comparison used saved embeddings, four Euler steps, four OpenBLAS
threads, and 512×512 images. The baseline already chained INT8 SwiGLU
on the GPU. The bookshop ran baseline, resident, resident, baseline.
The violin maker ran resident then baseline. Each run started in a
fresh process and physical VRAM was sampled every 200 ms.

| Weight configuration and prompt | Baseline denoise | Resident denoise | Baseline wall | Resident wall |
|---|---:|---:|---:|---:|
| INT8, bookshop, first pair | 62.97 s | 49.82 s | 75.11 s | 61.43 s |
| INT8, bookshop, second pair | 61.01 s | 50.16 s | 74.82 s | 61.72 s |
| INT8, violin maker | 71.58 s | 52.23 s | 85.80 s | 67.24 s |
| INT8 input and BF16-weight output, bookshop | 71.86 s | 60.17 s | 86.55 s | 76.81 s |

The two bookshop pairs averaged a 12.00 s denoising gain (19.4%).
The violin-maker baseline was slower than its baseline in the earlier
SwiGLU experiment (63.22 s). All runs used 280 INT8 projections, and
the resident runs kept activations on CUDA in all 80 single blocks.
The prototype used 373.61 MiB of block workspace. Sampled denoising
VRAM rose from 319 MiB to 421 MiB. Whole-run peak stayed at 599 MiB.

The repeated bookshop runs reproduced each mode's PNG byte for byte.
Cross-mode mean absolute RGB differences were 5.05/255 for the
bookshop and 9.06/255 for the violin maker. The bookshop sign remained
legible. The portrait kept its composition with different fingers and
workbench detail.

The mixed-format control used the same INT8 fused input projection in
each single block and the existing BF16 upload and FP32 GEMM for its
output projection. Both runs used 200 INT8 projections and 244 other
CUDA projections. Switching only the block schedule reduced denoising
by 11.68 s (16.3%) in this one pair. The mixed resident block used
374.00 MiB of workspace. Its sampled VRAM peaks matched the all-INT8
resident run. Mean absolute RGB difference in the mixed comparison was
3.05/255 and the bookshop sign remained legible.

The resident block can share its attention and workspace schedule
across weight formats. A lower-bit projection needs a GPU kernel that
can read and write device activations within that schedule. Per-layer
precision choices, image quality, and 4-bit performance on complete
generations are still open.

The build scripts, paired PNGs, timings, and GPU samples are in
`~/iris-lite-laptop/flux2-resident-int8.crHMsI`.

The integration check ran the same bookshop prompt against the previous
default. Denoising fell from 63.52 s to 53.78 s, with 599 MiB sampled
whole-run VRAM in both modes. The integrated path reproduced the
prototype PNG byte for byte. With a 350 MiB workspace cap, the fallback
completed all 280 INT8 projections. Integration logs are in
`~/iris-lite-laptop/flux2-resident-merge.HGNIjx`.

#### Q4_K placement in GPU-resident single blocks on the MX330

This scratch experiment used the resident INT8 single-block schedule
and packed whole input or output projections from the same BF16
checkpoint with ggml Q4_K. The input option kept QKV and the two MLP
inputs in one projection. The output option applied Q4_K to the
projection after attention and SwiGLU. Each option covered all 20
single blocks, or 80 calls at four steps. Other weights followed the
resident INT8 baseline. The two Q4_K weight payloads were 45.56 MiB per
input matrix and 20.25 MiB per output matrix, compared with about
81 MiB and 36 MiB for INT8, respectively.

The scratch adapter at Iris Lite `05ba58d` used the existing ggml
Pascal CUDA build at `5db9ef6`. It
streamed packed weights into a persistent graph buffer, supplied GPU
activation pointers, and used the FP32 graph output directly on the
device. It freed the graph buffers before VAE decode. The same binary
ran each mode. Its INT8 control reproduced the previous resident PNG
byte for byte.

The 512×512 runs used saved embeddings, four Euler steps, and four
OpenBLAS threads. Bookshop order was INT8, Q4_K output, Q4_K input,
and INT8. Violin-maker order was Q4_K input, Q4_K output, and INT8.
The combined bookshop run followed both sequences. Physical VRAM was
sampled at 200 ms intervals.

| Prompt and weight placement | Denoise | CUDA single blocks | Wall | Peak VRAM, denoise / full run | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Bookshop, INT8 first run | 53.91 s | 33.09 s | 67.28 s | 421 / 599 MiB | 7.91 GiB |
| Bookshop, Q4_K output | 50.54 s | 30.45 s | 62.00 s | 555 / 599 MiB | 7.22 GiB |
| Bookshop, Q4_K input | 49.48 s | 31.46 s | 65.76 s | 565 / 599 MiB | 6.34 GiB |
| Bookshop, INT8 second run | 49.52 s | 31.59 s | 63.96 s | 421 / 599 MiB | 7.91 GiB |
| Bookshop, Q4_K input and output | 51.23 s | 30.82 s | 63.68 s | 693 / 693 MiB | 5.63 GiB |
| Violin maker, Q4_K input | 49.38 s | 29.24 s | 64.37 s | 565 / 599 MiB | 6.34 GiB |
| Violin maker, Q4_K output | 51.84 s | 31.55 s | 64.21 s | 561 / 599 MiB | 7.22 GiB |
| Violin maker, INT8 | 52.33 s | 31.54 s | 64.24 s | 421 / 599 MiB | 7.91 GiB |

Input-only Q4_K had the shortest denoising time on both prompts. The
savings were 2.23 s against the mean bookshop INT8 time and 2.94 s for
the violin maker. The two bookshop INT8 runs differed by 4.39 s, and
the input-only variant took about the same wall time as the INT8
baseline on both prompts. The two-format adapter's graph buffers
increased denoising VRAM even as packed weights reduced process RSS.
Using Q4_K for both projections saved more host memory and ran slower
than input-only Q4_K in the bookshop comparison.

All bookshop variants rendered the OPEN sign legibly. The portrait
preserved its composition with different hands and violin details.
Mean absolute RGB differences against resident INT8 were 9.86/255 and
13.62/255 with output-only Q4_K, and 15.77/255 and 17.69/255 with
input-only Q4_K, for bookshop and portrait respectively. These
same-seed differences describe pixel drift across two prompts.

The scratch build, packed test weights, timing logs, and labeled
comparison images are in `~/iris-lite-laptop/flux2-resident-q4k.c40mlb`.

#### GPU-resident double blocks on the MX330

The scratch build at `36889b0` kept the text and image activations on
CUDA from the first AdaLN through joint attention, both MLPs, and both
gated residual updates. Each block uploaded its input states once,
streamed the same BF16 attention weights and expanded INT8 MLP weights,
and read back its final states once. It reused the tiled joint
attention kernel and ran separate gate, up, and down INT8 GEMMs in
each stream. The baseline already used resident INT8 single blocks.

Runs used 512×512 images, saved embeddings, four Euler steps, and four
OpenBLAS threads. Bookshop order was baseline, resident, resident,
baseline. Violin-maker order was resident then baseline. Each run used
a fresh process. Wall times start from saved embeddings.

| Prompt | Double blocks, baseline / resident | Denoise, baseline / resident | Wall, baseline / resident |
|---|---:|---:|---:|
| Bookshop, seed 56, first pair | 17.55 / 11.05 s | 53.09 / 44.97 s | 66.27 / 58.17 s |
| Bookshop, seed 56, second pair | 18.89 / 11.95 s | 56.63 / 49.13 s | 72.49 / 64.60 s |
| Violin maker, seed 914 | 18.64 / 11.99 s | 57.10 / 50.28 s | 71.86 / 64.76 s |

The resident schedule saved 6.70 s (36.5%) in double blocks and 7.48 s
(13.5%) of denoising on average. All runs used 280 INT8 projections
and 80 resident single blocks. The resident runs used the new
schedule for all 20 double-block calls and needed 201.60 MiB of
workspace for one double block. Sampled peaks were 421 MiB during
denoising and 599 MiB for the whole run in both modes. Peak host RSS
was 7.91 GiB in the baseline and 7.73 GiB with resident double blocks.

The repeated bookshop runs reproduced each mode's PNG byte for byte.
Starting from identical inputs to the first double block, the
resident path differed from the baseline by 0.034% relative L2 in the
image stream and 0.0052% in the text stream.
Mean absolute cross-mode RGB differences were 6.73/255 for the
bookshop and 12.69/255 for the violin maker. Both bookshop images kept
the OPEN sign legible. The portrait kept its composition with changes
in the hands, instrument, and wood shavings. All three FLUX.2
regressions passed with the prototype enabled, including image-to-image.

Scripts, timings, GPU samples, and comparison images are in
`~/iris-lite-laptop/flux2-resident-double.kgFItn`.

In the integration check, bookshop denoising fell from 54.14 s to
45.75 s, with a 599 MiB whole-run peak in both modes. The integrated
INT8 output matched the prototype PNG byte for byte, and the shared
FP32 path matched its previous PNG. All three FLUX.2 regressions
passed. The workspace probe at 190 MiB rejected the resident double
block and completed the separate INT8 projection. Logs are in
`~/iris-lite-laptop/flux2-double-merge.beIG1x`.

#### FP32 GPU-resident double blocks on the MX330

This experiment used the original BF16 weights and FP32 GEMMs for
both modes. The resident double block reused the INT8 block's CUDA
schedule and tiled joint attention. It streamed gate, up, and down
weights one projection at a time and widened them in shared scratch.
The block workspace layout required about 275.56 MiB at 512×512.
Single blocks already used the resident FP32 path in both modes.

The 512×512 bookshop prompt used seed 56, saved embeddings, four Euler
steps, and four OpenBLAS threads. Fresh processes ran baseline,
resident, resident, baseline in order. Wall times start from saved
embeddings. All four runs used 444 CUDA FP32 projections and 80
resident single blocks. The resident runs also used all 20 resident
double blocks.

| Pair | Double blocks, baseline / resident | Denoise, baseline / resident | Wall, baseline / resident |
|---|---:|---:|---:|
| First | 27.67 / 17.37 s | 103.82 / 88.69 s | 123.47 / 110.67 s |
| Second | 27.71 / 19.57 s | 104.46 / 90.27 s | 123.31 / 114.70 s |

Denoising saved 14.66 s (14.1%) on average. Double blocks accounted
for 9.22 s of that difference. Both modes reached a 655 MiB sampled
GPU peak and 608.0 MiB of explicit shared workspace. Peak host RSS
averaged 10.17 GiB in the baseline and 10.69 GiB with resident double
blocks. The two runs within each mode matched byte for byte. Across
modes, 550 of 786,432 RGB channel values differed, each by one level
out of 255. This comparison used one prompt and seed.

The integrated FP32 path passed all three FLUX.2 regressions. The
260 MiB workspace probe rejected the resident double block and
completed the separate FP32 projection. The integrated INT8 path
reproduced its previous benchmark PNG byte for byte.

Scripts, timing logs, and images are in
`~/iris-lite-laptop/flux2-fp32-resident-double.oLhRHK`.

#### CUDA block profiling and single-block chaining on the MX330

The expanded INT8 build at `ff8396a` used resident CUDA single and
double blocks as its baseline. Each single block still ran AdaLN on
the CPU, uploaded the normalized state, downloaded the projection
result, and applied the gated residual on the CPU. The prototype
reused the double block's CUDA AdaLN and residual kernels, computed
the shared modulation once per denoising step, and kept the state on
CUDA through all 20 single blocks. It used the same INT8 projections,
BF16 attention weights in the double blocks, and four Euler steps.

Background app activity was reported during the original series.
One bookshop baseline took 116.70 s overall, including 52.4 s in
VAE decode, so the timing series was repeated.
During decode, the share of GPU samples at 50% utilization or
higher fell from 41% in the first baseline to 9% in the outlier.
The median active GPU clock was 1,708 MHz in both runs.

The rerun used the same prototype, 512×512 images, saved FP32
embeddings, and four OpenBLAS threads. After one warm-up, each run
started in a fresh process. Bookshop order was baseline, chained,
chained, baseline. Violin-maker order was baseline then chained.
Wall time starts from saved embeddings.

| Prompt | Single blocks, baseline / chained | Denoise, baseline / chained | VAE decode, baseline / chained | Wall, baseline / chained |
|---|---:|---:|---:|---:|
| Bookshop, seed 56, first pair | 34.49 / 30.33 s | 46.76 / 42.81 s | 12.0 / 12.8 s | 62.03 / 57.54 s |
| Bookshop, seed 56, second pair | 34.00 / 29.80 s | 46.25 / 42.43 s | 12.4 / 12.6 s | 60.91 / 57.14 s |
| Violin maker, seed 914 | 34.04 / 30.20 s | 46.29 / 42.35 s | 12.9 / 12.0 s | 61.27 / 56.38 s |

Chaining saved 4.07 s on average in the single blocks, 3.90 s
(8.4%) in denoising, and 4.38 s (7.1%) overall. The three pairs
used 80 resident INT8 single blocks, 20 resident double blocks,
and 280 INT8 projections per run. Sampled denoising peak VRAM
was 421 MiB for the baseline and 439 MiB with chaining. Peak
whole-run VRAM was 599 MiB in both modes. Peak process RSS was
about 7.73 GiB for the baseline and 7.72 GiB with chaining.
Windows kept at least 5.3 GiB of physical memory available in the
rerun samples. WSL recorded zero swap I/O during the timed runs.
Median GPU clock in denoising samples at 50% utilization or higher
was 1,708 MHz in every pair.

Each rerun reproduced its original PNG byte for byte. Moving AdaLN
and the residual to CUDA changes floating-point rounding. Mean
absolute RGB differences across modes were 5.93/255 for the bookshop
and 6.81/255 for the violin maker. The OPEN sign stayed legible, and
both scenes kept their composition with changes in fine details.

At 512×512 the state has 1,536 rows and 3,072 FP32 channels (18 MiB).
Chaining removes 19 round trips per step, or 2,736 MiB across four
steps. The additional workspace is one state plus 36 KiB for
modulation. The double blocks, the transition to the single blocks,
and the final layer still use the existing host boundaries.

CUDA events measured individual phases in separate bookshop runs
from the original series.
Times are cumulative across 80 single and 20 double blocks. The
baseline also spent 2.80 s on CPU AdaLN and modulation and 0.33 s
on the CPU residual within the single blocks.

| Phase | Single, baseline | Single, chained | Double, baseline |
|---|---:|---:|---:|
| INT8 GEMMs | 17.95 s | 17.96 s | 3.07 s |
| FP32 GEMMs | — | — | 3.21 s |
| Tiled attention | 6.24 s | 6.24 s | 1.57 s |
| Weight uploads | 3.27 s | 3.28 s | 2.19 s |
| BF16 widening | — | — | 0.22 s |
| INT8 activation quantization | 0.37 s | 0.36 s | 0.09 s |
| Activation and metadata uploads | 0.67 s | 0.16 s | 0.18 s |
| Activation downloads | 0.69 s | 0.03 s | 0.19 s |
| Host weight staging | 5.23 s | 2.33 s | 3.51 s |

The profiled runs measured 1.17 s less activation copy time in the
single blocks. Host staging measures the CPU copy from mapped
weights into pinned buffers. It varies across fresh processes and
fell in the double blocks as well, from 3.51 s to 2.01 s. The event
intervals exclude some kernels and include submission overhead.
Use the uninstrumented pairs to compare wall time.

In the repeated bookshop control, both modes used CUDA AdaLN and the
residual kernel with one modulation calculation per step. With
chaining first, the single blocks took 30.232 s. Restoring the host
round trip after every block took 31.722 s. This pair estimates a
1.49 s saving from removing those transfers and their synchronization.
The control and chained PNGs matched byte for byte.

The double blocks spent 3.21 s in FP32 GEMMs for Q, K, V, and
attention output across both streams. Combining the QKV projections
would reduce dispatches and could change GEMM efficiency, while
processing the same weights and arithmetic. Single-block INT8
GEMMs and tiled attention account for a larger share of denoising.
Double-block activation and metadata copies took 0.37 s in total,
with AdaLN and both residuals already on CUDA.

All three FLUX.2 regressions passed with the prototype enabled.
Chaining was exercised by the text-to-image cases. The image-to-image
case exercised the existing schedule.

Rerun scripts, timings, images, and Windows and WSL resource samples
are in `~/iris-lite-laptop/flux2-block-boundary-rerun.RQ62Q4`.
The original timing and profiling data are in
`~/iris-lite-laptop/flux2-block-boundary.BlDRlC`.

#### Default CUDA single-block chaining for text and reference images

The hybrid engine uses one single-block scheduler for text-to-image,
single-reference, and multi-reference generation. The scheduler uses the
existing FP32 GEMMs with weights widened from BF16 or the existing INT8
projections, according to the loaded model and sidecar. It retains the state
and shared modulation vector on CUDA across the sequence. A failed chain
restarts from the original host state using the per-block schedule.

The 512×512 text-to-image checks used the bookshop prompt, seed 56, saved
embeddings, four steps, and four OpenBLAS threads. The baseline uses
`IRIS_CUDA_SINGLE_CHAIN=0` on the same binary.

| Projection path | Single blocks, baseline / chained | Denoise, baseline / chained | Wall, baseline / chained | Sampled peak VRAM, baseline / chained |
|---|---:|---:|---:|---:|
| Expanded INT8 | 36.93 / 29.91 s | 50.66 / 42.37 s | 67.35 / 57.70 s | 599 / 599 MiB |
| FP32 | 74.68 / 64.74 s | 94.64 / 85.56 s | 107.86 / 106.89 s | 655 / 681 MiB |

These are individual integration pairs. The monitored INT8 pairs above give
the repeatable speed estimate. In the FP32 pair, the peak device workspace
rose from 608 to 626 MiB under the 640 MiB default cap, and VAE decode varied
from 10.8 to 17.1 s. The FP32 image changed by one level out of 255 in 382
of 786,432 RGB channel values. Both INT8 images matched their respective
prototype PNGs byte for byte.

The 256×256 editing checks used the regression's 256×256 reference and
four steps. Both precisions kept the full single-block sequence on CUDA
in all four steps. The two-reference checks used two 256×256 references
and completed both chains in their two-step runs.

| Projection path | Single-reference denoise, baseline / chained | Single-reference workspace, baseline / chained | Two-reference workspace, chained |
|---|---:|---:|---:|
| Expanded INT8 | 33.61 / 30.08 s | 276.1 / 288.1 MiB | 339.9 MiB |
| FP32 | 72.22 / 76.54 s | 524.0 / 536.0 MiB | 581.0 MiB |

The FP32 chained edit had a 30.32 s second step, compared with 22.34 s
in the baseline. GPU utilization reached 50% or higher in 44% of its
samples, compared with 58% in the baseline. Its other three steps were
each faster. A reverse-order repeat took 69.18 s with per-block
execution and 59.17 s with chaining, and each mode reproduced its
previous PNG byte for byte. Across modes, 82 RGB channel values
differed by one level out of 255. Available Windows memory fell to
about 4.0 GiB in the recorded GPU runs, and WSL swap usage reached
about 292 MiB.

At 512×512, the 384 MiB INT8 and 616 MiB FP32 cap probes used the
per-block CUDA fallback for all 80 single blocks. The FP32 PNG matched
the per-block baseline byte for byte. In the INT8 probe two VAE
convolutions also fell back, and 14 RGB channel values differed by one
level out of 255.

All three FLUX.2 regressions passed with expanded INT8 and separately
with FP32. The CPU-only OpenBLAS build passed the quick test.
Integration logs and images are in
`~/iris-lite-laptop/flux2-single-chain-merge.L88Lb0`.

## Historical upstream CUDA comparison

Recorded 2026-10-31. Compared this fork at `c08d239` against
[antirez/iris.c at `ff97831`](https://github.com/antirez/iris.c/commit/ff97831)
(upstream commit dated 2026-10-23). These are historical measurements, not a
claim about later upstream versions.

### What the October comparison showed

Use upstream as the long-term integration base, preserving this fork's direct
BF16 loading, bounded weight streaming, and VAE memory handling. Upstream is
faster when the pipeline fits, but the fork remains useful even on the 16 GB
RTX 5060 Ti: upstream selected CPU VAE decoding for Z-Image at 1024 square.
No backend integration was implemented during this comparison.

### Method

Unmodified source snapshots exported with git archive to /tmp, leaving the repository and its existing binary unchanged. CUDA toolkit /opt/cuda, GCC, -O3, native GPU targets sm_86 (8 GiB Ampere) and sm_120 (5060 Ti). Both builds enable OpenBLAS. Fork retains its normal --use_fast_math CUDA flag; upstream retains its normal flags. Each implementation runs sequentially, each image in a fresh process, one preliminary run and one repeat. Same local model weights, prompt "A red apple on a wooden table", seed 123, 4 FLUX.2 steps or 8 Z-Image steps, at 512 and 1024 square. Default mmap behavior. No model downloads.

GPU 0 was an Ampere GPU with 8192 MiB that also drove the desktop. About 794 MiB was occupied initially.
Primary test GPU: RTX 5060 Ti, 16311 MiB, essentially idle initially. Observed PCIe link under load: Gen 4 x8.

Elapsed wall time includes process startup through output saving. Memory is sampled process VRAM via nvidia-smi approximately every 0.15-0.25 seconds, so short-lived peaks can be missed. Logs also record internal stage times. Repeat means fresh-process repeat, not persistent interactive inference; filesystem caching is not guaranteed, particularly for Z-Image. Runs selecting CPU fallback are terminated at the diagnostic; this does not imply upstream cannot complete on CPU, and their partial elapsed time is not a performance result.

The local Z-Image BF16 variant uses diffusion_pytorch_model.safetensors.index.bf16.json. Upstream expects the standard index filename. A temporary directory links to the same weights and exposes the index under that name; no weights or source code are changed. GPU-specific launch wrappers select the native binary and the temporary layout where needed.

### Source findings

- Fork: block-by-block mmap weight streaming; FLUX cache budget one fifth of VRAM capped at 1.5 GiB; Z-Image invalidates block weights after use. Useful when a transformer exceeds VRAM, but repeatedly transfers weights over PCIe and does not automatically use all available VRAM for residency.
- Upstream: explicit iris_dev.h abstraction with CUDA/HIP and Metal implementations. Models own their device weight buffers, avoiding the fork's host-pointer-keyed weight-cache lifetime constraints and reuse of iris_metal names for CUDA operations.
- Upstream FLUX.2, FLUX.3, and Z-Image transformer device loaders attempt to upload all transformer weights. Allocation failure selects CPU inference. Qwen3 can also select CPU after device allocation failure.
- Upstream has a CUDA tensor-core FlashAttention-2 style forward kernel for head dimension 128, equal query/KV head counts and noncausal attention; other cases use cuBLAS tiled attention. The fork normally uses cuBLAS attention, bounding scores/probabilities to 384 MiB, with separate custom fallback kernels. Both remain quadratic in attention compute; FlashAttention reduces score-matrix traffic and workspace, not the mathematical complexity of attention.
- Upstream fuses per-head normalization with RoPE and uses pinned host staging buffers for uploads. The staging buffers overlap CPU packing and DMA; this is distinct from asynchronously prefetching next-block weights while computing the current block, which neither implementation provides as a general low-VRAM inference strategy.
- Fork uses cudaMallocAsync/cudaFreeAsync where available, with a fallback. Upstream uses ordinary device allocations and synchronizes on free, but keeps reusable model workspaces and weights, limiting allocations during steady-state inference.
- Fork VAE uses TF32 convolution, bounded 128 MiB im2col tiles, fused upsample-convolution, and pressure-triggered residual spilling. Upstream uses channels-last f32 activations and BF16 convolution matrices with f32 accumulation, bounded 256 MiB im2col scratch, and explicit upsampling. These numerical and layout differences require image validation; timing alone does not establish image quality.
- Upstream includes FLUX.3, ROCm, new tokenizer corrections and other model fixes absent from this fork. FLUX.3 is not a common-model performance comparison because the fork does not implement it.

### Interpretation limits

This is a small practical comparison on two specific cards, with one repeat per case, not a statistical benchmark suite. Different commits include tokenizer/model changes, and different kernels use different numerical precision. Images need not match pixel-for-pixel. A single prompt cannot rank image quality. Denoising includes weight transfers in the fork, so a speedup for upstream cannot be attributed solely to FlashAttention without profiling or controlled kernel swaps.

### RTX 5060 Ti results (native sm_120)

Process wall time includes startup, model loading, encoding, denoising, decode, saving and process teardown; denoising comes from the program timer. Process VRAM is sampled peak, not whole-board usage. Second-run values are shown where completed.

| Model | Size | Implementation | Wall time (s) | Denoising (s) | Peak process VRAM (GiB) | Outcome |
|---|---:|---|---:|---:|---:|---|
| flux2 | 512 | fork | 5.402 | 3.582 | 2.63 | completed |
| flux2 | 512 | upstream | 4.033 | 0.923 | 9.08 | completed |
| flux2 | 1024 | fork | 10.543 | 7.956 | 3.50 | completed |
| flux2 | 1024 | upstream | 6.620 | 3.171 | 13.35 | completed |
| zimage | 512 | fork | 30.847 | 15.406 | 1.38 | completed |
| zimage | 512 | upstream | 49.939 | 2.485 | 13.41 | completed |
| zimage | 1024 | fork | 34.487 | 31.818 | 3.10 | completed |
| zimage | 1024 | upstream | — | 11.136 | 12.27 | CPU fallback: Decoding image...VAE: GPU decode failed, using the CPU |

### Output comparison

- flux2 512: mean absolute RGB difference 5.479 on the 0–255 scale. This measures similarity, not perceptual quality.
- flux2 1024: mean absolute RGB difference 2.241 on the 0–255 scale. This measures similarity, not perceptual quality.
- zimage 512: mean absolute RGB difference 0.829 on the 0–255 scale. This measures similarity, not perceptual quality.

### Source references

Inspect these at the measured commits before porting changes:

| Responsibility | Fork | Upstream |
|---|---|---|
| Backend API and ownership | `iris_cuda.h`, `iris_cuda.cu` (Metal-compatible names and pointer cache) | [`iris_dev.h`](https://github.com/antirez/iris.c/blob/ff97831/iris_dev.h), [`iris_cuda.cu`](https://github.com/antirez/iris.c/blob/ff97831/iris_cuda.cu) |
| FLUX weight residency | `iris_cuda_release_streaming_weight`, `iris_cuda_clear_streaming_weights` | `dev_load_flux` in [`iris_transformer_flux.c`](https://github.com/antirez/iris.c/blob/ff97831/iris_transformer_flux.c) |
| Z-Image BF16 loading and streaming | `iris_transformer_zimage.c` | `zi_transformer_load_safetensors`, `zi_dev_load` in [`iris_transformer_zimage.c`](https://github.com/antirez/iris.c/blob/ff97831/iris_transformer_zimage.c) |
| Text encoder GPU memory | `qwen3_forward_gpu` in `iris_qwen3.c` | `qwen3_dev_prepare`, `qwen3_forward_dev` in [`iris_qwen3.c`](https://github.com/antirez/iris.c/blob/ff97831/iris_qwen3.c) |
| VAE peak memory and convolution | `iris_vae.c`, `iris_cuda.cu`, `iris_cuda_kernels.cu` | `vae_decode_dev`, `vdev_resblock` in [`iris_vae.c`](https://github.com/antirez/iris.c/blob/ff97831/iris_vae.c) |

### Reproduction details

Native 5060 Ti build commands, each run in its own source snapshot:

```sh
# Fork c08d239
make cuda NVCC=/opt/cuda/bin/nvcc CUDA_PATH=/opt/cuda CUDA_ARCH=sm_120

# Upstream ff97831
make cuda NVCC=/opt/cuda/bin/nvcc CUDA_HOME=/opt/cuda GPU_ARCH=sm_120 OPENBLAS=1
```

Example local model directories:

- `./models/flux-klein-4b`
- `./models/zimage-turbo-bf16`

The upstream Z-Image directory was a temporary symlink view exposing the BF16
index under `transformer/diffusion_pytorch_model.safetensors.index.json`.
The index contents and referenced shard files were identical. Do not rename
or modify the original weights to repeat this test.

For each build, run twice sequentially, selecting the 5060 Ti explicitly:

```sh
# List the available GPUs and select the index for the card under test.
nvidia-smi --query-gpu=index,name --format=csv
read -r -p 'GPU index: ' GPU_INDEX
CUDA_VISIBLE_DEVICES="$GPU_INDEX" OPENBLAS_NUM_THREADS=8 ./iris \
  -d ./models/flux-klein-4b \
  -p "A red apple on a wooden table" --seed 123 --steps 4 \
  -W 512 -H 512 -o /tmp/iris-comparison.png -v
```

Repeat at 1024 square. For Z-Image, select the BF16 model directory (the
standard-layout view for upstream) and use `--steps 8`. The binaries reported
OpenBLAS configured for 16 threads despite the environment setting above.
Measure process wall time separately from the program's stage timers. Sample
`nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits`
and filter by the inference PID for process VRAM.

### Validation

Both native sm_120 builds passed their existing `make test` FLUX suites on the RTX 5060 Ti: 3 passed, 0 failed each (64x64 txt2img, 512x512 txt2img, 256x256 img2img). Optional Z-Image and FLUX.3 suites were not auto-detected in the temporary build directories. Z-Image was exercised by the separate benchmark runs above. No FLUX.3 inference was tested. The comparison used isolated snapshots and did not modify the implementation in this repository.

### Assessment

Upstream is the stronger foundation for model coverage and GPU execution when weights and workspaces fit: FLUX.3, ROCm, explicit device APIs, resident weights, fused normalization/RoPE and FlashAttention. The fork remains valuable for direct BF16 loading, bounded weight streaming and VAE memory management. On the 16 GB 5060 Ti, upstream won FLUX.2 wall time and common-model denoising, but lost Z-Image one-shot wall time at 512 due to loading and selected CPU VAE decoding at 1024. The 1024 upstream fallback run was stopped immediately, so no complete end-to-end latency is reported for it.

A practical consolidation would use upstream as the base and port the fork's low-memory loading, streaming and VAE improvements. A resident path when the complete pipeline fits, with a budgeted offload path otherwise, would combine the advantages. Persistent-process latency was not measured here; the expectation that it amortizes upstream's loading cost is an inference from retained model state.

### Earlier fork measurements

Before integration, Z-Image Turbo BF16 at 1024×1024 and eight Euler steps
used 3.45 GiB of peak board memory and took 37.05 seconds to denoise on an
8 GiB Ampere GPU. The table below reports sampled process VRAM, a different
memory metric.

A separate ComfyUI comparison measured 26.20 seconds for the first complete
workflow and 12.29 seconds for a repeat in the same process with the same prompt.
That repeat reused model objects and the prompt embedding, which differs from
the fresh-process timings below.
