# MX330 laptop baseline and hardware setup

This document records the laptop test environment, standalone microbenchmarks, native Windows vs. WSL2 copy measurements, and baseline full-image profiles on the 2 GiB GeForce MX330.

- [Hardware and software environment](#hardware-and-software-environment)
- [Unified CUDA on the MX330](#unified-cuda-on-the-mx330)
- [Fast on the laptop CPU](#fast-on-the-laptop-cpu)
  - [Projection and attention probes](#projection-and-attention-probes)
  - [CPU thread scheduling](#cpu-thread-scheduling)
  - [AVX-512 VNNI projections](#avx-512-vnni-projections)
- [Four-step Quality on the laptop CPU](#four-step-quality-on-the-laptop-cpu)
- [oneDNN and custom VNNI projections](#onednn-and-custom-vnni-projections)
- [CPU INT8 integration](#cpu-int8-integration)
- [Double-block VNNI projections](#double-block-vnni-projections)
- [Double-block VNNI integration](#double-block-vnni-integration)
- [AVX2 CPU projections](#avx2-cpu-projections)
- [Tiled CPU attention](#tiled-cpu-attention)
- [CPU projection and double-block profile](#cpu-projection-and-double-block-profile)
- [VNNI cache reuse and loop unrolling](#vnni-cache-reuse-and-loop-unrolling)
- [AVX2 unrolling and automatic CPU threads](#avx2-unrolling-and-automatic-cpu-threads)
- [Automatic CPU threading integration](#automatic-cpu-threading-integration)
- [Automatic threading in the CUDA CLI](#automatic-threading-in-the-cuda-cli)
- [FP32 matrix operations (CPU vs. MX330 vs. Intel Iris Plus)](#fp32-matrix-operations)
- [Native Windows versus WSL2 transfer latency](#native-windows-versus-wsl2-transfer-latency)
- [First WSL offload implementation and full-image baseline](#first-wsl-offload-implementation-and-full-image-baseline)
- [Resolution and thread scaling (256×256 and 384×384)](#resolution-and-thread-scaling-256256-and-384384)
- [CUDA projection phase breakdown](#cuda-projection-phase-breakdown)
- [Double-buffered weight upload (Dropped)](#double-buffered-weight-upload-dropped)
- [Two, three, and four denoising steps](#two-three-and-four-denoising-steps)
- [Alternative Quality schedules at two and three steps](#alternative-quality-schedules-at-two-and-three-steps)
  - [Three-step schedules for previews and finished images](#three-step-schedules-for-previews-and-finished-images)
  - [Quality preset integration](#quality-preset-integration)
- [End-to-end baseline before compact checkpoints](#end-to-end-baseline-before-compact-checkpoints)
- [One-step Klein on the MX330](#one-step-klein-on-the-mx330)
  - [RDM prompt and resolution checks](#rdm-prompt-and-resolution-checks)
  - [Fast geometry at three resolutions](#fast-geometry-at-three-resolutions)
- [Native Quality generation at 512, 768 and 1024](#native-quality-generation-at-512-768-and-1024)
- [Original BF16 and Quality at 1280](#original-bf16-and-quality-at-1280)
- [Progressive resolution with Quality](#progressive-resolution-with-quality)
  - [Adding a 768 step before 1024](#adding-a-768-step-before-1024)
  - [Native 1024 controls for the mug portrait](#native-1024-controls-for-the-mug-portrait)
  - [Progressive preset integration](#progressive-preset-integration)
  - [Choosing a progressive finish](#choosing-a-progressive-finish)
  - [Rectangular generation and high-resolution edits](#rectangular-generation-and-high-resolution-edits)
  - [Full-size CUDA reference trial](#full-size-cuda-reference-trial)
  - [Station lettering at step two](#station-lettering-at-step-two)
- [Final image upscaling on the MX330](#final-image-upscaling-on-the-mx330)
  - [Face restoration with GFPGAN](#face-restoration-with-gfpgan)
  - [Lanczos color with x2plus detail](#lanczos-color-with-x2plus-detail)
  - [Integrated 2x upscaling](#integrated-2x-upscaling)
  - [Packing 3x3 neighborhoods on CUDA](#packing-3x3-neighborhoods-on-cuda)
  - [Checking x2plus tile joins](#checking-x2plus-tile-joins)

---

## Hardware and software environment

Measured starting 2026-11-29. The laptop runs Windows 11 with:
- **CPU:** Intel Core i7-1065G7 (4 cores, 8 threads)
- **System RAM:** 24 GiB total (Ubuntu WSL2 exposed ~11 GiB of RAM and OpenBLAS 0.3.26)
- **Integrated GPU:** Intel Iris Plus Graphics (Vulkan 1.2; DirectML on D3D12 explicitly selecting the Intel unified-memory adapter)
- **Discrete GPU:** 2 GiB NVIDIA GeForce MX330 (Pascal, compute capability `sm_61`, PCIe 3.0 ×4 maximum reported)
- **NVIDIA Driver / CUDA:** Native driver 582.66, CUDA toolkit 12.4

---

## Unified CUDA on the MX330

On 2026-12-31 we built both targets in a separate WSL2 directory from
`c4006c8` with CUDA 12.4, driver 582.66 and OpenBLAS 0.3.26. The MX330
reports compute capability 6.1 and 2,048 MiB VRAM. The unified binary
used the default automatic selection without a mode override. The
hybrid-only target below was retired after this check. On current
revisions, use `make cuda` and pass `--cuda-mode hybrid` to force it.

```sh
make cuda GPU_ARCH=sm_61 OPENBLAS=1
cp iris ../cuda
make cuda-offload GPU_ARCH=sm_61 OPENBLAS=1
cp iris ../cuda-offload
```

Each invocation used a fresh process, `-v --blas-threads 4 -W 512 -H 512`,
default TAEF2 and a fresh prompt. The three checks reused earlier inputs
so that we could also compare the PNGs against archived results.

- Fast, one step, 48 text rows. [Tea set](#rdm-prompt-and-resolution-checks), seed 731.
- Quality, four steps, 128 rows. [Conservatory portrait](encoder-and-vae.md#portrait-and-multi-reference-coverage), seed 5101.
- Quality edit, four steps, 128 rows. [Mint pot and cloth](encoder-and-vae.md#edit-fidelity-and-multi-reference-validation), seed 2403 with `herbs.png`.

The table gives wall time from process start through PNG output, peak
process RSS and system-wide VRAM sampled every 200 ms. Each row uses
one pair with both sets of weights in the WSL file cache. The first
value in each pair is `make cuda-offload`, the second is `make cuda`.

| Workload | Wall (s) | RSS (GiB) | Peak VRAM, both | CUDA workspace, both |
|---|---:|---:|---:|---:|
| Fast | 10.71 / 10.46 | 4.155 / 4.157 | 345 MiB | 297.8 MiB |
| Quality | 31.14 / 31.87 | 4.163 / 4.164 | 363 MiB | 314.0 MiB |
| Quality edit | 44.60 / 45.72 | 4.204 / 4.206 | 569 MiB | 521.0 MiB |

All ten PNGs matched the corresponding archived images byte for byte.
Automatic mode selected hybrid INT8 for both Qwen3 and FLUX.2. The two
builds reported identical CUDA counters, including five resident double
blocks, a chain of 20 single blocks, 25 tiled attention calls with
head-major Q/K and 55 INT8 projections with overlapped uploads and
panel GEMMs per step. TAEF2 ran on CUDA for all decodes and the edit
encode. `make test-cuda-policy` also passed.

The first Fast pair (11.03 / 12.40 s) had a clock adjustment. The
first Quality pair (32.05 / 50.95 s) started with automatic mode and
only 825,493 of 994,734 transformer pages resident. Its first step
took 22.73 s and WSL swapped out 69 pages. We repeated both pairs in
reverse order, releasing the other model's transformer from the file
cache before switching models. The reported pairs had no WSL swap I/O.

On AC, median active GPU clocks in the table ranged from 1,695 to
1,708 MHz and peak temperature reached 74 °C. Windows had at least
4,048 MiB available but CPU usage reached 100% and WSL timestamps
occasionally moved backwards. Use these runs to check routing, output
and memory. Small timing differences are inconclusive. Commands,
logs, PNGs and `validate.py` are in `~/iris-lite-laptop/unified-mx330.aBbjPR`.

After removing the separate target, we repeated the Fast tea scene
with `IRIS_CUDA_MODE=cpu` in the environment and `--cuda-mode hybrid`
on the command line. The CLI selected hybrid, used CUDA for Qwen3,
FLUX.2 and TAEF2, and reproduced the legacy PNG byte for byte.

## Fast on the laptop CPU

On 2026-12-31 we ran the shipped Fast checkpoint on the i7-1065G7
(four cores, eight logical CPUs) in Ubuntu WSL2. The `make blas`
binary at `c919ccf` linked OpenBLAS 0.3.26 (SkylakeX) and had no CUDA
dependency. Each process encoded the [tea prompt](#rdm-prompt-and-resolution-checks)
from scratch (38 tokens, 48 rows), ran one step with 1,072 transformer
rows and decoded with TAEF2. The prompt, seed and dimensions match the
[MX330 run](#unified-cuda-on-the-mx330).

```sh
make blas
threads=4
OPENBLAS_NUM_THREADS=$threads ./iris -v --blas-threads "$threads" \
  -d ~/models/iris-lite-fast --seed 731 -W 512 -H 512 \
  -p "Exactly two blue cups to the left of one red teapot on a bare white table, soft studio photograph, no other objects." \
  -o tea.png
```

We warmed the text and transformer files before each run and reversed
the order for the second pair. The table follows execution order.
The projection and attention columns cover only the 20 single blocks
and are included in denoising. Projection time includes unpacking,
the output concatenation and both matrix multiplications.

| BLAS threads | Wall | Text | Denoising | Projections | Attention | Decode | Involuntary context switches |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 53.88 s | 3.5 s | 44.28 s | 31.52 s | 2.46 s | 5.6 s | 4,358 |
| 8 | 62.90 s | 3.0 s | 51.43 s | 35.76 s | 5.62 s | 8.0 s | 1,478,542 |
| 8 | 91.43 s | 6.8 s | 75.26 s | 55.99 s | 7.49 s | 8.9 s | 2,198,548 |
| 4 | 69.32 s | 5.1 s | 57.82 s | 40.55 s | 3.33 s | 5.8 s | 8,748 |

All four PNGs matched byte for byte. Compared with the archived MX330
image, mean absolute RGB error was 1.44/255. Both backends showed two
blue cups and a red teapot missing its spout. Peak RSS stayed at
4.54 GiB. The laptop ran on AC with no WSL swap I/O and at least
5,755 MiB available on Windows. Median Windows CPU usage including WSL
was 55–59% with four threads and 100% with eight. Both repeats slowed
down. These runs cannot separate thermal effects from scheduling or
background activity. Use four threads as the comparison point for
this laptop. The CPU build leaves the thread count to OpenBLAS unless
the caller specifies it.

At four threads the two projections accounted for 58–59% of wall
time. The input projection alone took 21.85–27.89 s. Double blocks
took 9.36–12.89 s in total. Prioritize sustained projection throughput
and check the cost of switching between BLAS and head-parallel attention
before changing defaults.

### Projection and attention probes

The scratch harness used the same compiler flags and OpenBLAS library.
It read the Fast transformer's first single-block INT8 matrices and
supplied deterministic synthetic FP32 activations. Each call processed
1,072 rows. The input projection maps 3,072 columns to 27,648 and the
output projection maps 12,288 to 3,072. Timings use
`CLOCK_MONOTONIC_RAW` and exclude allocation, warm-up and output checks.

| Output rows per tile | BLAS threads | Input projection | Output projection | Largest tile |
|---:|---:|---:|---:|---:|
| 128 | 4 | 1,082 ms | 471 ms | 6 MiB |
| 256 (current) | 4 | 1,082 ms | 466 ms | 12 MiB |
| 512 | 4 | 1,048 ms | 431 ms | 24 MiB |
| 1,024 | 4 | 970 ms | 448 ms | 48 MiB |
| 256 | 8 | 786 ms | 330 ms | 12 MiB |

These are medians of three calls per configuration with varied order.
The instrumented copy of `iris_linear_int8_cpu` matched the production
function exactly on these inputs. At 256 rows and four threads, only
37 ms and 19 ms respectively fell outside `cblas_sgemm`, including
weight expansion and loop overhead. A larger tile saves some calls but
costs extra memory. The eight-thread result varied considerably on a
second sweep starting OpenBLAS at eight threads. At 256 rows the output
projection ranged from 329 to 1,184 ms over five calls.

For self-attention, the harness varied the worker count in `mha_forward`
with 24 heads of width 128 and synthetic Q, K and V. With eight workers,
reducing BLAS threads from four to one took the median from 130.5 to
117.3 ms over five calls each. A single worker with four BLAS threads
took 213.4 ms. With single-threaded BLAS, relative L2 error against
the eight-worker, four-thread reference was 1.48 × 10⁻⁷. The tests
omit the cost of switching threads between operations in a real block.
Scripts and logs are in
`~/iris-lite-laptop/cpu-fast.DBTMSO`.

### CPU thread scheduling

On 2026-12-31 a scratch build at `206fbf6` replayed the first two
Fast single blocks at 512×512 on the same laptop. We restored the
same state after all five double blocks for each trial, using the
saved tea embedding and seed 731. We varied the order across three
rounds after a warm-up. Times are medians measured with
`CLOCK_MONOTONIC_RAW`. They include the cost of changing and restoring
the OpenBLAS thread count around attention. Attention workers process
independent heads and each worker calls BLAS.

| Projection BLAS threads | Attention BLAS threads | Head workers | Both blocks | Attention within both blocks | Involuntary switches |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 8 | 3.45 s | 298 ms | 14,078 |
| 4 | 1 | 4 | 3.42 s | 256 ms | 49 |
| 4 | 1 | 8 | 3.34 s | 228 ms | 242 |
| 5 | 1 | 8 | 3.75 s | 264 ms | 371 |
| 6 | 1 | 8 | 3.61 s | 249 ms | 485 |
| 7 | 1 | 8 | 3.21 s | 250 ms | 21,694 |
| 8 | 1 | 8 | 2.82 s | 259 ms | 44,729 |
| 8 | 8 | 8 | 2.86 s | 461 ms | 134,279 |

Using one BLAS thread inside attention reduced contention with eight
projection threads. The fastest median still had a wide range
(2.67–3.88 s). All runs with single-threaded attention BLAS had
relative L2 error of 5.42 × 10⁻⁸ against the four-thread control
after two blocks. The other runs matched the control exactly.

We then ran the same fresh-prompt Fast generation as above, twice per
configuration in reverse order. Both binaries started OpenBLAS with
four threads. The control kept four throughout. The trial used eight
for single-block projections and one inside each of the eight attention
workers for both single and double blocks. Text encoding, double-block
projections and TAEF2 stayed at four. We warmed both model files before
each run.

| Run order | Wall | Double blocks | Single blocks | Median Windows CPU | Involuntary switches |
|---|---:|---:|---:|---:|---:|
| Control | 54.70 s | 7.87 s | 35.89 s | 56% | 2,962 |
| Trial | 57.39 s | 10.35 s | 37.09 s | 99% | 406,752 |
| Trial | 64.62 s | 11.04 s | 43.54 s | 98.5% | 557,463 |
| Control | 66.53 s | 12.18 s | 42.77 s | 56% | 3,868 |

All four PNGs matched each other byte for byte. Compared with the
earlier CPU baseline, 26 pixels differed by at most one channel level,
including on the unmodified binary. Peak process RSS stayed around
4.54 GiB. The laptop ran on AC without WSL swap I/O and Windows had
at least 6,178 MiB available. CPU usage includes other processes.

The trial lost 2.69 s in the first pair and won 1.91 s in the second.
Its 20 single blocks were slower in both pairs, despite the faster
two-block replay. Host load and possible thermal drift limit timing
precision. Keep four BLAS threads as the laptop baseline and leave
the engine unchanged. The trial nearly saturated the CPU without a
repeatable end-to-end benefit. Scratch sources, timings and images
are in `~/iris-lite-laptop/cpu-schedule.10F3fv`.

### AVX-512 VNNI projections

On 2026-12-31 we tested native integer dot products on the i7-1065G7
with a scratch build of `e09c118`. Fast already stores both single-block
projection matrices in INT8. The CPU baseline expands them to FP32 for
OpenBLAS. The trial kept the same checkpoint and temporarily quantized
each token's activations, using the maximum absolute value divided by
127 as the scale for each group of adjacent input channels.

Four OpenMP workers packed weights in panels of 32 output channels.
The kernel processed eight tokens at once, added 128 to the signed
activations for `vpdpbusd` and subtracted 128 times the sum of the signed
weights from each INT32 dot product. It applied the activation and weight
scales in FP32. We checked 80 outputs per matrix and group size against
scalar integer dot products. OpenMP was confined to the experiment.

We captured both sets of activations from Fast single blocks 0, 9 and
19 using the saved tea embedding and seed 731. Each matrix processed
1,072 rows. Times are medians of 12 calls per cell, four per block
after warm-up with alternating order. They include quantization,
packing and rescaling, excluding allocation and checks. Error ranges
are relative L2 differences in projection outputs against four-thread
OpenBLAS on the same captured inputs.

| Activation scaling | Fused input | Output | Fused input error | Output error | Scratch per call, input / output |
|---|---:|---:|---:|---:|---:|
| FP32 baseline | 997 ms | 452 ms | — | — | 3 / 12 MiB |
| One scale per token | 201 ms | 104 ms | 1.08–1.67% | 2.17–3.64% | 3.52 / 14.07 MiB |
| Groups of 256 | 196 ms | 103 ms | 0.60–0.85% | 0.83–1.24% | 3.57 / 14.28 MiB |
| Groups of 64 | 211 ms | 110 ms | 0.43–0.58% | 0.55–0.85% | 3.74 / 14.94 MiB |

Groups of 64 gave the smallest errors and retained a 4.7× speedup
on the fused input and 4.1× on the output. Activation quantization
took 1.14 and 3.82 ms respectively. Median packing time averaged
across workers was 2.68 and 1.48 ms.

We used groups of 64 for all 40 single-block projections in two
512×512 Fast comparisons. Both builds encoded each prompt from scratch
with warm model files. Qwen3, double blocks, attention and TAEF2 stayed
unchanged. We reused the tea prompt and seed 731 above. For seed 5101
the prompt was “Close portrait of a smiling woman with curly dark hair
and freckles in a sunlit botanical conservatory, olive linen jacket,
shallow depth of field.” Rows follow execution order.

| Scene | CPU path | Wall | Denoising | Single blocks | Peak RSS | Mean absolute RGB difference from baseline (0–255) |
|---|---|---:|---:|---:|---:|---:|
| Tea | VNNI | 28.20 s | 20.36 s | 10.77 s | 4.55 GiB | 0.20 |
| Tea | OpenBLAS | 62.09 s | 52.81 s | 41.77 s | 4.54 GiB | — |
| Portrait | OpenBLAS | 67.14 s | 56.57 s | 44.04 s | 4.54 GiB | — |
| Portrait | VNNI | 37.08 s | 26.00 s | 14.16 s | 4.55 GiB | 0.93 |

The trial reserved an extra reusable 14.94 MiB alongside the existing
BLAS workspace. Peak process RSS rose by about 11 MiB. The laptop ran
on AC without WSL swap I/O. Windows had at least 6,163 MiB available.
The 40 VNNI calls took 7.10 s for tea and 10.12 s for the portrait
despite identical dimensions. With only one run per build per scene,
the exact speedup is uncertain. Both pairs saved about 30 s in the
single blocks alone. Composition and facial details looked very close
in these samples, though individual channel differences reached 37
for tea and 25 for the portrait.

The original prototype handled only these two shapes at 1,072 rows.
The local Fast images survived cleanup in `misc/cpu-vnni-qPk9Nn`.

## Four-step Quality on the laptop CPU

We rebuilt the group-of-64 VNNI prototype against `0512e4b` after
the original scratch directory was removed. The new wrapper accepts
multiples of eight rows for the same two single-block matrices.
We checked 1,024 outputs at each input width (3,072 and 12,288)
against scalar grouped dot products, including a zero activation group.

We reused the 512×512 portrait above with seed 5101. Quality padded the
43 prompt tokens to 128 rows, giving 1,152 rows with the image tokens.
Both runs used four OpenBLAS threads, fresh text encoding, warm model
files and TAEF2. Only the trial used four OpenMP workers for the two
INT8 projections. Both builds saved the 131,072 FP32 latent values
immediately after each Euler update. Each run continued from its own
latent so the comparison includes drift from earlier steps.

| CPU path | Wall | Denoising | Double blocks | Single blocks | Peak RSS |
|---|---:|---:|---:|---:|---:|
| OpenBLAS | 191.23 s | 181.29 s | 38.67 s | 142.35 s | 4.583 GiB |
| VNNI | 99.15 s | 89.05 s | 39.26 s | 49.51 s | 4.596 GiB |

The two projection timers fell from 127.49 to 31.90 s combined.
The trial made 160 VNNI calls and spent 0.33 s quantizing activations
in total. It reserved 15.94 MiB of extra scratch and peak process RSS
rose by 12.8 MiB. Double blocks now account for 44% of denoising time.

| After step | Relative L2 difference from OpenBLAS | Latent RMSE |
|---:|---:|---:|
| 1 | 0.050% | 0.00048 |
| 2 | 0.169% | 0.00156 |
| 3 | 0.753% | 0.00635 |
| 4 | 4.438% | 0.04636 |

The final Euler update spans about 0.717 of the schedule. The larger
final difference reflects both the step size and the different inputs
to each step. After decoding, the mean absolute RGB difference was
0.84 out of 255. At least 99% of channel values differed by six levels
or less. All 227 pixels with a channel difference above 50 were along
the jacket opening. The largest difference was 171. The smile, eyes
and freckles looked very similar.

We ran one pair on AC in the order shown. WSL recorded no swap I/O
during either Quality run. Windows samples showed at least 7,293 MiB
available and median CPU use of 60% and 62% respectively. Monitoring
started seven seconds into the baseline. This portrait supports a
substantial speedup with little visible change, but cannot establish
fidelity across prompts. A separate one-step Fast run reproduced the
archived VNNI portrait PNG byte for byte. The local scripts, kernel,
logs and images are in `misc/cpu-quality-mvJX1F` (ignored by Git).

## oneDNN and custom VNNI projections

On 2026-12-31 we compared the custom AVX-512 VNNI prototype with
oneDNN 3.15.0 (conda-forge OpenMP build) on the i7-1065G7. We extracted
the library in a WSL scratch directory. The engine has no oneDNN
dependency. We captured the first Fast single block's weights and
FP32 inputs to both projections during the portrait run with seed 5101
at 512×512. Each call processed 1,072 rows.

Both implementations used four threads, one activation scale per token
per group of 64 input channels and one weight scale per output channel.
The custom kernel biases activation bytes by 128 and corrects each
integer sum. oneDNN accepted signed INT8 activations with source scale
mask 3, groups `{1, 64}`, weight scale mask 2, transposed weights
(`ba`) and FP32 output. Its verbose log confirmed
`brg_matmul:avx512_core_vnni` on both shapes.

| Projection | Custom median | oneDNN median | Custom time reduction | Custom wins | Relative L2 between kernels |
|---|---:|---:|---:|---:|---:|
| Fused input, 3,072 → 27,648 | 263.0 ms | 320.9 ms | 18.1% | 20/20 | 4.65 × 10⁻⁷ |
| Output, 12,288 → 3,072 | 160.0 ms | 197.7 ms | 19.1% | 19/20 | 1.02 × 10⁻⁶ |

We warmed each implementation and alternated call order for ten pairs
per shape. A second sweep reversed the shape order and starting kernel.
Medians include activation quantization, packing and rescaling. They
exclude allocation, primitive creation, warm-up and output checks.
oneDNN requested 5.42 and 3.23 MiB of scratch respectively in addition
to the quantized inputs and scales. Both kernels differed from OpenBLAS
FP32 by 0.572% and 0.592% relative L2 on the two projections.
Both sweeps ran on AC with no WSL swap I/O. During the second sweep
Windows had over 11 GiB available. Absolute times varied with load.

Limiting oneDNN to AVX2 with `ONEDNN_MAX_CPU_ISA=AVX2` selected its
reference implementation for both descriptors. We skipped timing that
fallback. This checks dispatch for this recipe on this build. Actual
AVX2 hardware and alternative layouts still need separate tests.

Keep the custom kernel as the first integration candidate. The oneDNN
path reproduced the numerical behavior but took longer on this CPU.
These are projection measurements only. The local harness and logs are
in `misc/cpu-onednn-kxvV06` (ignored by Git).

## CPU INT8 integration

The [integrated kernel](../iris_cpu_int8.c) uses the prototype's
64-channel activation groups and 8×32 output tiles. It reuses the
transformer's 12 MiB FP32 projection tile on compact Klein 4B. Each
worker holds one packed weight panel. The rest holds a chunk of
quantized rows and scales. A short last tile uses zero padding and
writes only valid rows. This bounds scratch usage as resolution and
reference count grow. The prototype allocated an extra 14.94–15.94 MiB
for the two 512×512 cases above.

OpenBLAS supplies the thread count, capped at 32 workers and the
number of panels. The calling thread participates. Existing pthread
support replaces the experimental OpenMP dependency. Only the two
single-block projections use VNNI. CPU double blocks and Qwen3 keep
FP32 computation. Hybrid CUDA still gets first choice and keeps its
original per-operation fallback.

The standalone `make test-cpu-int8` checks the grouped arithmetic
against scalar dot products, including zero groups, short tiles,
unaligned scratch and multiple chunks. It also checks disabled dispatch,
unsupported dimensions and insufficient workspace. GCC and Clang passed
on the i7-1065G7, as did GCC with AddressSanitizer and UndefinedBehaviorSanitizer.
The portable CLI started under QEMU with a Nehalem CPU model and
the kernel test there selected the fallback. This checks instruction
selection only. We did not time inference on an older physical CPU.

On 2026-12-31 we repeated the seed 5101 portrait with four OpenBLAS
threads, fresh text, TAEF2 and the native BLAS build. Both 512×512
PNGs matched the corresponding VNNI prototype byte for byte.

| Model | VNNI calls | Wall | Peak RSS | RSS reduction vs. prototype |
|---|---:|---:|---:|---:|
| Fast | 40 | 31.71 s | 4.538 GiB | 10.4 MiB |
| Quality | 160 | 149.81 s | 4.583 GiB | 13.0 MiB |

Use these runs for dispatch, output and memory checks. Compilation
overlapped the Fast run. During a 65-second sample of Quality, Windows
CPU use averaged 76%. WSL swapped 98 pages in and 358 out over that
generation. Even the unchanged double blocks took 56.10 s compared
with 39.26 s in the earlier trial. These wall times do not establish
an end-to-end speed difference between implementations.

We also replayed the Fast inputs from the oneDNN comparison against
the OpenMP prototype. Two isolated sweeps used four and ten alternating
pairs per projection after warm-up, reversing the shape and starting
order in the second sweep. All FP32 outputs matched byte for byte.
Median input time was 248.3 ms for the prototype and 244.5 ms after
integration. Output time was 114.1 and 120.5 ms respectively. The
larger output-projection activations now require two chunks at 1,072
rows. Both sweeps ran on AC without WSL swap I/O.

For a 64×64 Fast tram with saved text and seed 294, `IRIS_CPU_VNNI=0`
matched the pre-integration OpenBLAS PNG exactly. Both `make blas-portable`
and the unified CUDA build with `--cuda-mode cpu` dispatched 40 VNNI
calls. Their images differed by 0.96/255 mean absolute RGB. Different
compiler targets can change FP32 results elsewhere in the pipeline.
The three original BF16 `make test` reference checks passed on the
MX330. Local logs and replay sources are in
`~/iris-lite-laptop/vnni-integration.s9ZNy7`.

## Double-block VNNI projections

On 2026-12-31 a scratch build of `bf9fa6c` reused the existing CPU
kernel for compact FLUX.2 double blocks. Both paths kept VNNI in the
single blocks. We tested the gate, up and down projections of each MLP
and the query, key, value and output projections of attention. The
attention score calculation, softmax, Qwen3 and TAEF2 stayed unchanged.

We used the seed 5101 portrait at 512×512 and four OpenBLAS threads
on the i7-1065G7. During the first step, each projection ran both
ways on identical inputs. We reversed the order between consecutive
blocks and passed the FP32 result to the next operation. Times sum
the calls across all five blocks and include activation quantization,
packing and rescaling. Errors are the range of relative L2 differences
from the FP32 projection outputs. Each row represents 15 MLP or 20
attention calls, with different weights.

| Model | Projections | Stream (rows) | OpenBLAS | VNNI | Relative L2 |
|---|---|---|---:|---:|---:|
| Fast | MLP | Image (1,024) | 5,258 ms | 1,522 ms | 0.49–1.00% |
| Fast | MLP | Text (48) | 441 ms | 92 ms | 0.36–1.13% |
| Fast | Attention | Image (1,024) | 2,230 ms | 642 ms | 0.36–0.88% |
| Fast | Attention | Text (48) | 197 ms | 53 ms | 0.25–0.65% |
| Quality | MLP | Image (1,024) | 5,066 ms | 1,386 ms | 0.46–0.98% |
| Quality | MLP | Text (128) | 896 ms | 216 ms | 0.36–1.10% |
| Quality | Attention | Image (1,024) | 2,259 ms | 635 ms | 0.36–1.04% |
| Quality | Attention | Text (128) | 360 ms | 100 ms | 0.21–0.57% |

Both streams benefited, including Fast's short text sequence. Total
projection time fell from 8.13 to 2.31 s for Fast and 8.58 to 2.34 s
for Quality. The probe allocated a separate comparison buffer. The
full runs below used only the existing 12 MiB projection workspace.

We warmed the model files and encoded the prompt from scratch in
each process. Rows follow execution order. Each trial ran both sets of
double-block projections with VNNI, 70 calls per step.

| Model | VNNI coverage | Wall | Denoising | Double blocks | Single blocks | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| Fast | Single and double | 21.53 s | 13.58 s | 2.90 s | 10.62 s | 4.538 GiB |
| Fast | Single only | 28.17 s | 19.85 s | 9.10 s | 10.70 s | 4.538 GiB |
| Quality | Single and double | 77.30 s | 66.13 s | 13.44 s | 52.37 s | 4.583 GiB |

Fast saved 6.64 s overall (24%), 6.19 s inside the double blocks.
The control matched the archived single-block VNNI PNG exactly. To
limit laptop runtime we reused the previous Quality PNG for the image
comparison. Its timing under load is unsuitable as a paired baseline.
The three full runs used AC power with no WSL swap I/O. Median
Windows CPU use was 65–67% with at least 4,950 MiB available.

Mean absolute RGB differences from single-block VNNI were 1.70/255
for Fast and 1.31/255 for Quality. Facial details and composition
looked very close. Individual channel changes reached 70 and 111
respectively. This covers one portrait per model. The results support
integrating both projection families for both streams and checking
another scene and an edit. Scripts, logs and images are in
`misc/cpu-double-3Ji5zo` locally (ignored by Git).

## Double-block VNNI integration

The [FLUX.2 transformer](../iris_transformer_flux.c) now routes compact
CPU projections through one function. Each double block has four
attention projections and three MLP projections per stream. Five blocks
over two streams give 70 VNNI calls per step, in addition to the 40
single-block calls. The verbose profile reports both counts. Attention
scores and softmax still use FP32. The CPU kernel and the 12 MiB
transformer scratch allocation are unchanged.

The same dispatch covers reference images. Hybrid CUDA gets the first
attempt and retains its FP32 fallback. Unsupported CPU configurations
and `IRIS_CPU_VNNI=0` also use the existing FP32 implementation.
`make test-cpu-int8` checks both short text lengths with the shared
tile, including the 9,216-channel MLP output projection.

On 2026-12-31 both integrated portraits reproduced the double-block
prototype PNGs byte for byte. We reused the same 512×512 prompt, seed
5101, warm files, fresh encoding, four OpenBLAS threads and TAEF2.

| Model | VNNI calls (double / single) | Double blocks | Single blocks | Wall | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Fast | 70 / 40 | 2.86 s | 12.32 s | 23.11 s | 4.54 GiB |
| Quality | 280 / 160 | 13.57 s | 55.75 s | 80.02 s | 4.58 GiB |

These are single observations on AC power. Median Windows CPU use was
66% and 73% respectively. WSL recorded no swap I/O on Fast and wrote
1,108 pages on Quality. Use the paired Fast trial above for the
before-and-after comparison.

At 256×256, Fast generated a yellow tram in snow (seed 294). Quality
turned the same single-block reference red in two steps (seed 295,
140 double-block and 80 single-block calls). Compared with single-block
VNNI alone, the mean absolute RGB differences were 2.04 and 0.28 out
of 255 respectively. Both edits kept the tram and street layout.

At 64×64 with saved tram embeddings, disabling VNNI reproduced the
original CPU PNG byte for byte. Forced hybrid CUDA reported no CPU
VNNI calls. All three FLUX.2 reference tests passed in the CUDA build.
Local comparison images are in `misc/cpu-merged-Ze3Qsx` (ignored by Git).

## AVX2 CPU projections

On 2027-01-01 we added an AVX2 and FMA path to the
[grouped INT8 kernels](../iris_cpu_int8.c). Runtime selection prefers
AVX-512 VNNI. Both kernels share the 64-channel quantizer, row chunks,
worker scheduling and existing FP32 workspace. AVX2 packs eight output
columns at once and uses signed activations. It multiplies unsigned
weight magnitudes by activations carrying the weight signs. Even with
weights of −128 the largest absolute pair sum is 32,512, within the
signed 16-bit range of the AVX2 multiply-add. The next reduction and
accumulation use 32-bit integers.

### Fast portrait on the i7-1065G7

We ran `make blas CPU_ARCH_FLAGS=-march=haswell` in WSL2 and set
`OPENBLAS_CORETYPE=Haswell` for OpenBLAS 0.3.26. This limited the
baseline and surrounding math to the same instruction set. The CPU
itself supports AVX-512 VNNI. We forced AVX2 first, then the FP32
fallback, using four threads, AC power and warm weights. Each fresh
process encoded the same prompt and wrote a 512×512 PNG with seed 5101,
Fast, one step and TAEF2. WSL recorded no swap I/O during either run.

| `IRIS_CPU_INT8` | Encoding | Double blocks | Single blocks | Wall | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `avx2` | 1.9 s | 5.77 s | 21.35 s | 33.08 s | 4.53 GiB |
| `0` | 3.5 s | 9.36 s | 35.52 s | 52.64 s | 4.54 GiB |

AVX2 handled all 189 Qwen3, 70 double-block and 40 single-block
projections. Wall time fell by 37% in this single pair. The mean
absolute RGB difference was 1.82/255, with 99% of channel differences
at or below 11. The same binary on automatic VNNI produced a
byte-identical PNG to AVX2. We excluded that run from timing because
a CUDA build was running concurrently. These results do not establish
speed on older processors with different caches and instruction throughput.

### Projection checks

We replayed the two [captured single-block projections](#onednn-and-custom-vnni-projections)
and used deterministic synthetic inputs for five smaller shapes. The
table reports median milliseconds for four rounds after one warm-up,
alternating FP32 → VNNI → AVX2 with the reverse order. Each call includes
conversion, packing, threading and scaling. Workspace allocation and
output comparisons are outside the timer.

| Projection | Rows × input × output | FP32 | AVX2 | AVX-512 VNNI |
|---|---|---:|---:|---:|
| Single input | 1072 × 3072 × 27648 | 1228.6 | 830.0 | 273.8 |
| Single output | 1072 × 12288 × 3072 | 526.8 | 359.6 | 141.4 |
| Qwen3 K/V | 43 × 2560 × 1024 | 3.43 | 1.83 | 1.09 |
| Qwen3 gate/up | 48 × 2560 × 9728 | 31.93 | 13.86 | 5.48 |
| Qwen3 down | 128 × 9728 × 2560 | 59.06 | 35.66 | 13.58 |
| Double attention | 256 × 3072 × 3072 | 41.79 | 31.77 | 12.13 |
| Double MLP output | 1024 × 9216 × 3072 | 452.8 | 276.8 | 107.8 |

AVX2 beat FP32 in 28 of 28 pairs. AVX2 and VNNI matched byte for
byte on all seven shapes. Relative L2 errors against FP32 on the two
captures were 0.572% and 0.592%. Absolute timings varied with load.

`make test-cpu-int8` passed with GCC and Clang, including the extreme
signed values and partial tiles. GCC AddressSanitizer and
UndefinedBehaviorSanitizer checks also passed. Under QEMU the portable
kernel test selected AVX2 on Haswell and FP32 on Nehalem. The generic
build of the test used FP32. All three FLUX.2 references passed with
the CUDA build on the MX330. Local images, logs and replay code are
in `misc/cpu-avx2-3aehEs` (ignored by Git).

## Tiled CPU attention

The [FLUX.2 BLAS path](../iris_transformer_flux.c) now processes up to
256 queries at a time in single and double blocks. Each worker packs
one head's keys and values into existing transpose buffers. Joint
attention packs text first, then image and reference tokens. Every
query still uses all keys and one FP32 softmax across the complete row.
The same code handles compact and original checkpoints. The generic
flash attention path and GPU kernels are unchanged.

OpenBLAS uses up to one head worker per configured BLAS thread, capped
at the number of heads. Workers handle any remaining heads when the
split is uneven. The previous implementation cached the worker
count selected for the first model. BLAS builds now size their score
buffer for `workers × min(256, tokens) × tokens` floats instead of
`heads × tokens × tokens`. As before, a larger allocation is reused
for later smaller calls. Metal builds retain full score storage for
the batched GPU fallback.

### Attention replays

On 2027-01-01 we compared the previous code at `8ef23ec` and the
integrated code on the i7-1065G7 in WSL2. We used four OpenBLAS
threads, AC power and deterministic FP32 inputs with 24 heads of
width 128. Each shape had 128 text tokens plus one token per 16×16
image patch. Timings include packing, thread startup and both matrix
products. We ran the previous version, the tiled version twice, then
the previous version again, with one warm-up per process.

| Image size | Tokens | Score buffer, old → tiled | Self attention, ms | Joint attention, ms | Timed calls per version and type |
|---|---:|---:|---:|---:|---:|
| 512×512 | 1,152 | 121.5 → 4.5 MiB | 165.7 → 138.0 | 168.6 → 145.7 | 6 |
| 768×768 | 2,432 | 541.5 → 9.5 MiB | 654.0 → 569.3 | 663.8 → 674.3 | 4 |
| 1024×1024 | 4,224 | 1,633.5 → 16.5 MiB | 1,955.3 → 2,011.4 | 2,374.9 → 1,949.3 | 2 |

These are median times for one attention call. All 12 tiled outputs
matched the corresponding previous output byte for byte. At 1024×1024
the joint attention harness used about 238 MiB peak RSS versus 1,957 MiB
previously. These processes held synthetic inputs and outputs without
model weights. The memory reduction is consistent across sizes. The
timings vary too much to claim a speedup at every resolution. WSL
recorded no swap I/O during the comparison.

The initial sweep at 1,152 tokens included 64, 128, 256, 384 and 512
query rows. With eight workers and strided K/V, 64 rows increased median
self-attention time from 149 to 229 ms. Packing K/V, using four workers
and processing 256 rows took 134 ms. Larger tiles offered little
additional benefit on this CPU.

### Fast portrait and correctness checks

The 512×512 Fast portrait has 48 text rows and 1,072 tokens in total.
For this shape the score buffer fell from 105.2 to 4.19 MiB. Separate
replays with ten timed calls per version and type gave median
self-attention times of 134.4 → 139.0 ms and joint attention times
of 153.0 → 121.0 ms. All four tiled outputs matched the baseline.

The complete runs used seed 5101, a fresh prompt, TAEF2, the native
OpenBLAS build, VNNI and four threads. We read both model files before
each run. All four PNGs were byte-identical.

| Run order | Wall | Single-block attention | Peak RSS | Major page faults |
|---|---:|---:|---:|---:|
| Tiled | 30.63 s | 4.00 s | 4,509 MiB | 1 |
| Previous | 27.83 s | 3.72 s | 4,639 MiB | 0 |
| Previous | 36.90 s | 3.80 s | 4,638 MiB | 916 |
| Tiled | 26.35 s | 3.03 s | 4,508 MiB | 5 |

Both pairs saved about 130 MiB of peak process memory. End-to-end speed
is inconclusive. The first pair showed no WSL swap I/O, but unrelated
projections also ran slower in the tiled run. The second pair had
unequal file I/O and median Windows CPU utilization of 81% and 80%.
Keep tiling for its memory reduction and unchanged outputs.

`make test-cpu-attention` checks both paths against scalar attention
without weights. It covers short sequences, tile boundaries, partial
tiles and uneven head assignment. The test passed with AddressSanitizer
and UndefinedBehaviorSanitizer at one, three and eight OpenBLAS threads.
All three FLUX.2 references passed on the CUDA build. Local replays,
logs and comparison images are in `misc/cpu-attention-AGBacG` (ignored
by Git).

## CPU projection and double-block profile

The [grouped INT8 kernel](../iris_cpu_int8.c) spent most of its time
multiplying, rescaling and storing results. The fused single-block input
projection alone took 35% of block time on both Fast and Quality. Within
double blocks the largest cost was the image MLP.

### First transformer pass

We instrumented a scratch copy of `f5fb2db` on the i7-1065G7 under WSL2,
on AC, with native GCC and four OpenBLAS threads. Each process encoded
the 512×512 conservatory portrait prompt from scratch (seed 5101, 43
tokens, padded to 48 Fast or 128 Quality rows). We stopped after five
double and twenty single blocks, before the final projection, sampling
update and decode. The timings cover one pass even for four-step Quality.
The AVX2 column forces `IRIS_CPU_INT8=avx2` on the same native build.

| Time in seconds | Fast VNNI | Quality VNNI | Fast AVX2 |
|---|---:|---:|---:|
| All 25 blocks | 13.147 | 14.155 | 27.067 |
| Multiply, rescale and store | 8.728 | 9.298 | 22.777 |
| Joint and self-attention | 2.929 | 3.321 | 2.932 |
| Quantize activations | 0.205 | 0.214 | 0.191 |
| Pack weights | 0.198 | 0.242 | 0.164 |
| Projection worker start, scheduling and join | 0.082 | 0.080 | 0.081 |
| Other block work | 1.004 | 1.000 | 0.922 |

These are individual profiles for locating costs. Timing probes, CPU
frequency and OS activity limit comparisons between runs. We read both
model files before each run and selected the lower-I/O trace of two for
each VNNI model. Fast and Quality recorded 10 and 4 major faults in those
traces. The other runs saw 90 and 189 faults with about 1.18 and 2.32 GiB
of filesystem input. Packing then measured 0.537 and 1.395 s. The timers
include stalls when accessing mapped weights. No run showed WSL swap-ins.

| Five double blocks, ms | Fast VNNI | Quality VNNI |
|---|---:|---:|
| Image MLP projections | 1,319 | 1,261 |
| Joint attention | 621 | 672 |
| Image Q, K, V and output projections | 607 | 594 |
| Text MLP projections | 81 | 174 |
| Text Q, K, V and output projections | 48 | 90 |
| SwiGLU | 39 | 38 |
| Remaining work including normalization, RoPE and residuals | 143 | 158 |
| Total | 2,858 | 2,988 |

Across the twenty single blocks, input projections took 4.54 and 4.96 s,
output projections 2.62 and 2.75 s. Splitting the input projection,
applying SwiGLU and concatenating for output together took about 0.61 s
on each model. We estimated concatenation by subtracting projection time
from the surrounding interval.

### Projection accounting

Each trace contains 189 Qwen3, 70 double-block and 40 single-block
projections. For each row chunk we timed quantization and projection
separately with a monotonic clock. For each phase we used the worker
that finished last, timing packing within its projection loop. The
intervals before that worker started and after it finished through join
include scheduling delays. This avoids summing concurrent work across
cores. Attention uses separate workers.

The transformer launched 780 pthreads across 260 phases. Running the
same dispatch loop with empty jobs took 50 ms (median of nine trials).
Qwen3 launched 1,134 pthreads across 378 phases and took 72 ms in the
empty control. Actual Qwen3 projection time, excluded from the block
table, was 635 ms on Fast and 1,282 ms on Quality with VNNI. Packing
and worker overhead each took roughly 115–118 ms per fresh prompt.

### Workspace and row tile checks

We replayed the [captured Fast projections](#onednn-and-custom-vnni-projections)
on VNNI. For the output projection, 12 MiB fits 832 of 1,072 rows at
once. Increasing scratch to 16 MiB avoided a second packing pass. After
warm-up, two uninstrumented sweeps alternated order on each pair and
reversed the initial order between sweeps.

| Sweep | 12 MiB median | 16 MiB median | Faster with 16 MiB |
|---|---:|---:|---:|
| 12 MiB first | 111.4 ms | 104.1 ms | 10/12 |
| 16 MiB first | 115.0 ms | 111.7 ms | 6/12 |

An initial sweep including the instrumented build gave 3/6 wins for
16 MiB. A separate four-round check of 8, 6 and 4 rows per 32-column
tile gave input medians of 238, 265 and 280 ms and output medians of
120, 121 and 130 ms. Warm-up and final outputs matched byte for byte
within each replay.

Keep the current workspace, tile and thread policy. Prioritize reuse of
packed weights inside the multiply loop. A secondary experiment could
reduce single-block split and concatenation copies. Local scripts and
traces are in `misc/cpu-profile-T8vTrd` (ignored by Git).

## VNNI cache reuse and loop unrolling

We tested scratch variants of [the CPU kernel](../iris_cpu_int8.c) at
`eea3aab` on AC in WSL2 with GCC 13.3, `-O3 -march=native -ffast-math`
and four OpenBLAS threads. The i7-1065G7 has 48 KiB L1 data and 512 KiB
L2 per core. Its 32-column packed weight panels occupy 102 KiB for
the single-block input and 408 KiB for the output.

### Captured Fast projections

We replayed [both 1,072-row inputs](#onednn-and-custom-vnni-projections)
with 12 MiB of projection scratch. Each candidate ran against the
original kernel in two sweeps of eight pairs per shape, alternating order
and reversing the starting order between sweeps. We excluded warm-up and
compared the full FP32 outputs byte for byte at warm-up and on the last
round. All checks passed. Each cell gives the median percentage change
in paired wall time and the number of faster calls out of 16.

| Change | Input | Output |
|---|---:|---:|
| Reuse 1,024-wide weight slices over 128 rows | +1.3% (7) | +6.1% (3) |
| Interleave four activation bytes per row across eight rows | +3.9% (6) | +4.7% (6) |
| Interleave activations and their scales | −3.1% (10) | −0.9% (8) |
| Interleave both and fully unroll the dot loop | −5.0% (12) | −4.8% (13) |
| Fully unroll the dot loop alone | −7.7% (13) | −7.5% (13) |

Slicing reduces the active weight set to 34 KiB but adds partial sum
loads and stores. Short exploratory sweeps also covered widths 512 and
768 and row counts 64 and 256. None gave a clear reason to keep the
extra buffering. The interleaved layout won only 10/16 input and 9/16
output pairs against unrolling alone in a direct comparison.

The simplest variant adds `#pragma GCC unroll 16` to the four-byte loop
inside `multiply_panel`. Each group of 64 needs 16 iterations. GCC
emitted all 256 vector dot products for the 8×32 tile in sequence,
eliminating repeated register moves and stack accesses inside that loop.
The function grew from 3,088 to 4,954 bytes. Weight layout, workspace,
activation precision and accumulation order stayed unchanged.

### Checks across the pipeline

We repeated the [first-pass profile](#cpu-projection-and-double-block-profile)
with a wrapper around every grouped projection. It touched the weight
pages before timing, rotated through all six orders for the three kernels
and checked every FP32 output byte. The table sums time inside the calls,
excluding the comparisons, attention, decode and other model work.

| Model and projection calls | Original | Unrolled | Unrolled + interleaved |
|---|---:|---:|---:|
| Fast Qwen3 (189) | 0.632 s | 0.579 s | 0.562 s |
| Fast double (70) | 1.935 s | 1.789 s | 1.826 s |
| Fast single (40) | 7.542 s | 6.916 s | 7.021 s |
| **Fast total** | **10.109 s** | **9.284 s** | **9.408 s** |
| Quality Qwen3 (189) | 1.665 s | 1.473 s | 1.455 s |
| Quality double (70) | 2.408 s | 2.213 s | 2.141 s |
| Quality single (40) | 9.237 s | 8.719 s | 8.251 s |
| **Quality total** | **13.310 s** | **12.404 s** | **11.846 s** |

Both variants matched the original for all 598 calls. Quality recorded
40 major faults and 2.32 GiB of filesystem input across the process,
versus seven faults and 46 MiB for Fast. Neither run showed WSL swap-ins.
Compare variants within each run. These single passes cannot establish
full generation speed or a model-specific advantage for interleaving.

We integrated loop unrolling alone in the shared VNNI kernel. It saved
8.2% and 6.8% across the projection calls. Interleaving added work to
quantization and gave mixed incremental results. The native object
compiled from the integrated source matched the tested object byte for
byte. GCC emitted the unrolled loop in both native and portable builds.
`make test-cpu-int8` passed for VNNI, AVX2 and the FP32 fallback with
GCC 13.3 and Clang 18.1. All three FLUX.2 references passed on the
unified CUDA/OpenBLAS build with the same reported errors as before.

A complete native Fast generation with unrolling, the same portrait,
seed 5101 and TAEF2 matched the [saved tiled baseline](#tiled-cpu-attention)
PNG byte for byte. It took 19.29 s wall time with 4,509 MiB peak RSS,
eight major faults and no WSL swap I/O. Denoising took 13.17 s and
TAEF2 decode took 5.1 s. This was a correctness check without a paired
timing control. Local scripts and traces are in `misc/cpu-cache-yr2eHw`
(ignored by Git).

## AVX2 unrolling and automatic CPU threads

We tested scratch builds of `03ca23f` on the i7-1065G7 under WSL2 on
AC power. The laptop has four physical cores and eight logical CPUs.
The AVX2 runs used GCC `-march=haswell`, `OPENBLAS_CORETYPE=Haswell`
and `IRIS_CPU_INT8=avx2`. This exercises the fallback on a VNNI-capable
processor. It cannot establish throughput on an AVX2-only processor.

### AVX2 loop

We repeated the [VNNI unrolling experiment](#vnni-cache-reuse-and-loop-unrolling)
on the AVX2 dot-product loop with the same two 1,072-row Fast captures.
We used four threads, one warm-up and four measured rounds, reversing
the order each round. The full FP32 outputs matched byte for byte in
the warm-up and last round.

| Unroll request | Input median | Output median |
|---|---:|---:|
| Current | 614.8 ms | 282.6 ms |
| 2 | 599.0 ms | 306.0 ms |
| 4 | 589.5 ms | 285.0 ms |
| 8 | 580.1 ms | 295.1 ms |
| 16 | 664.9 ms | 354.7 ms |

GCC emitted identical AVX2 code for the current loop and the 8× request.
The difference between those rows illustrates run noise. Full unrolling
lost all eight comparisons. In a separate alternating six-pair check,
4× won three pairs per shape. Median paired changes were +0.1% for input
and −0.9% for output. Keep the existing AVX2 loop.

### Where to use more threads

In the stock build, one OpenBLAS setting controls three different kinds
of parallel work. The INT8 projection workers do their own math, while
each attention worker calls BLAS twice per query tile. With concurrent
heads, BLAS can also schedule work internally.

| Median time, 512×512 Fast shapes | Four threads | Eight threads |
|---|---:|---:|
| VNNI input projection | 217.8 ms | 166.3 ms |
| VNNI output projection | 115.1 ms | 93.5 ms |
| AVX2 input projection | 581.9 ms | 461.7 ms |
| AVX2 output projection | 304.1 ms | 250.4 ms |
| Self-attention, 24 heads | 120.7 ms | 464.1 ms |

Projection replays varied the worker count in a single process, with
four timed calls per VNNI configuration and two for AVX2. Attention used
six calls per setting in two processes with the thread count set before
launch. The deterministic attention outputs were identical across 2, 3,
4, 6 and 8 threads.

In a second sweep we changed the OpenBLAS count at runtime and varied
the head workers independently. At four head workers, median attention
times for four, two and one BLAS threads were 262.2, 130.6 and 122.6 ms.
One BLAS thread changed the result by at most 3.58 × 10⁻⁷ in this replay.
Two matched four exactly. The startup and runtime sweeps had different
host loads, so compare settings within each sweep.

### Fast generations and automatic selection

The scratch Linux CLI counted logical CPUs in the process affinity mask
and distinct physical cores from their sysfs sibling lists. It used the
logical count for grouped INT8 projections and the physical count for
OpenBLAS and attention workers, subject to the existing thread limits.
We then tried capping OpenBLAS at one or two threads during tiled
attention and restoring the previous setting after the workers joined.
Startup checks covered a partial affinity mask, two siblings, two separate
cores, an explicit `OPENBLAS_NUM_THREADS` and a higher-priority
`--blas-threads` override.

We ran Fast at 512×512 with TAEF2, the same portrait prompt, seed 5101,
48 text rows and fresh text encoding. We read the transformer and text
encoder weights before each launch. Each row lists individual runs.
Counts are INT8 workers / attention head workers / OpenBLAS threads
during attention. The last column compares decoded RGB against the
four-thread control for the same backend, on a 0–255 scale.

| Backend and setting | Counts | Wall time (s) | Single-block attention (s) | Mean absolute difference |
|---|---|---:|---:|---:|
| VNNI, stock default | 8 / 8 / 8 | 28.87 | 12.91 | 0 |
| VNNI, `--blas-threads 4` | 4 / 4 / 4 | 22.17, 22.15 | 4.28, 4.48 | 0 |
| VNNI, `OPENBLAS_NUM_THREADS=4` at launch | 4 / 4 / 4 | 19.83 | 3.74 | 0 |
| VNNI, automatic | 8 / 4 / 4 | 21.10, 23.80 | 6.08, 8.23 | 0 |
| VNNI, automatic | 8 / 4 / 2 | 17.85, 24.42 | 3.05, 4.79 | 0 |
| VNNI, automatic | 8 / 4 / 1 | 16.64, 16.96 | 2.65, 2.78 | 1.33 |
| AVX2, four threads at launch | 4 / 4 / 4 | 39.44 | 3.44 | 0 |
| AVX2, automatic | 8 / 4 / 2 | 35.33 | 2.96 | 1.34 |
| AVX2, automatic | 8 / 4 / 1 | 34.00 | 2.58 | 1.27 |

The stock eight-thread run recorded 4.81 million involuntary context
switches. The two VNNI runs with one BLAS thread during attention
recorded 2,355 and 2,774. Their PNGs matched each other. Two BLAS
threads preserved the VNNI control PNG on both runs. That result did
not carry over to AVX2. In a separate Haswell attention replay, even
two BLAS threads changed FP32 values by up to 5.66 × 10⁻⁷ versus four.
Small rounding differences can grow through subsequent quantized layers.

These are exploratory runs on January 1–2, 2027. Windows background
load and clock speeds varied, and some runs incurred file I/O. WSL
reported no swap traffic. The second VNNI 8 / 4 / 2 run slowed in both
projections and attention. Keep the [earlier 15.15 s result](encoder-and-vae.md#shared-cpu-convolution-integration)
as a separate measurement. This trial shows the cost of nested
parallelism, with insufficient evidence for a new best time.

### Low-load VNNI repeat

On January 2 we repeated the portrait with the same scratch binary
for both runs. We waited for low background activity before each launch,
ran automatic selection first and left 24 seconds between generations.
The control used `--blas-threads 4`, which disables automatic selection.

| Fast 512×512 | Automatic (8 / 4 / 1) | Manual (4 / 4 / 4) |
|---|---:|---:|
| Wall time | 14.51 s | 17.83 s |
| Denoising | 11.43 s | 15.01 s |
| Single-block input + output projections | 5.63 s | 7.57 s |
| Single-block attention | 2.50 s | 3.33 s |
| TAEF2 decode | 1.8 s | 1.8 s |
| Involuntary context switches | 2,552 | 306,445 |
| System CPU time across threads | 8.13 s | 41.58 s |
| Peak RSS | 4.40 GiB | 4.40 GiB |

One-second Windows samples put median CPU use by other measurable
processes at 2.5% and 1.9%, respectively, excluding WSL, System and
Idle. Median processor performance was 192% and 204% of nominal.
Neither run swapped. Only the automatic run incurred major page
faults (11). Each PNG matched its earlier counterpart byte for byte,
so the 1.33-level mean RGB difference between settings persisted.

**Decision.** Automatic selection cut wall time by 3.32 s (18.6%) in
this pair. The lower contention and faster projections make it worth
testing on a second CPU. One pair cannot establish a typical speedup.
Keep the AVX2 kernel and current defaults for now. OpenBLAS thread
settings are process-wide, so isolate changes from other library users.
Local scripts, logs and images are in `misc/avx-threads-3EGx11`
(ignored by Git).

## Automatic CPU threading integration

The Linux OpenBLAS CPU CLI now enables the [8 / 4 / 1 schedule tested
above](#low-load-vnni-repeat) on this laptop. The counts come from
process affinity, physical cores and the initial OpenBLAS limit. The
same FLUX.2 code covers prompt encoding, single and double blocks,
generation and reference edits. Interactive sessions configure the
policy once when loading the model.

The CLI opts in after model detection. Library callers, GPU builds,
other model families, explicit thread counts and systems without
readable topology keep their existing behavior. During parallel
attention the CLI temporarily sets OpenBLAS to one thread. The tests
check that the previous count is restored after both joint and
self-attention. Automatic projection workers are capped at 32 and
reduced further when the weight panels would crowd out the activation
tile. A synthetic 32-worker request exercises this limit on the laptop.

The integrated native build generated the same 512×512 Fast portrait
in **14.28 s** with 4.41 GiB peak RSS. Denoising took 11.00 s. Single
blocks accounted for 8.48 s, including 5.51 s for input and output
projections, 2.30 s for attention, 0.33 s for splitting the fused
projection and 0.14 s for SwiGLU. All 299 compact projections used
VNNI (189 Qwen3, 70 double-block, 40 single-block). The PNG matched the
automatic prototype byte for byte. This was a single integration check.
Use the paired runs above for the comparison with manual threading.

Both `make blas` and `make blas-portable` passed startup checks with
one logical CPU, sibling pairs, separate cores and a partial affinity
mask. Manual and environment overrides disabled the automatic policy.
The CLI flag took precedence over the environment.

The CPU kernel tests passed for grouped projections and tiled attention.
The native build passed `make test-quick` with the original checkpoint.
The portable build completed a 128×128 four-step Quality reference edit
with forced AVX2, covering 189 Qwen3, 280 double-block and 160 single-block
projections. On the MX330 the CUDA build passed all three FLUX.2
`make test` cases. These were correctness checks. Local logs and outputs
are in `misc/threads-integrated-NDb1j8` (ignored by Git).

## Automatic threading in the CUDA CLI

We enabled the Linux CPU thread policy in a scratch CUDA/OpenBLAS
build of `ef3ff26` on the MX330 laptop. The CPU pair used the same
binary with `--cuda-mode cpu`, first with `--blas-threads 4` and then
with automatic threading. We repeated the Fast portrait above with
fresh text encoding, seed 5101, TAEF2 and a 512×512 PNG. We read both
weight files before each launch. Windows background CPU medians were
1.4–3.1% and WSL recorded no swap traffic.

| Execution and CPU threads, in run order | Wall (s) | Qwen3 (s) | Denoising (s) |
|---|---:|---:|---:|
| CPU, manual four | 18.11 | 0.7 | 15.31 |
| CPU, automatic | 13.85 | 0.9 | 10.79 |
| Hybrid, shipped default (eight) | 9.88 | 3.5 | 4.65 |
| Hybrid, automatic | 8.78 | 2.5 | 4.50 |
| Hybrid, manual four | 9.30 | 2.5 | 4.44 |
| Hybrid, automatic | 8.55 | 2.5 | 4.40 |
| Hybrid, shipped default (eight) | 8.98 | 2.5 | 4.48 |

With CPU execution, automatic threading cut wall time by 23.5% in
this pair. Involuntary context switches dropped from 439,440 to 2,391.
Both PNGs matched the respective CPU-only build controls byte for byte.
The mean RGB difference between thread settings remained 1.33 out of 255.

With `--cuda-mode hybrid`, all five PNGs were identical. CUDA handled
all 25 attention calls and both block types, with 297.8 MiB peak device
workspace. The first launch incurred more file I/O. Subsequent in-engine
generation times were 7.7–7.8 s across settings. The wall-time spread
does not establish a repeatable hybrid speedup.

**Integration.** The Linux CUDA CLI with OpenBLAS now applies the policy
when the active backend reports CPU execution. We verified forced CPU
mode and automatic fallback with the GPU hidden, as well as manual
overrides and affinity masks. With the MX330 visible, both automatic
and forced hybrid mode retained their original thread settings. The
integrated CPU run took 14.61 s and matched the automatic prototype PNG
byte for byte. See also the [separate encoder placement experiment](encoder-and-vae.md#cpu-qwen3-with-hybrid-cuda-denoising).
Trial logs and images are in `misc/cuda-threads-14cG8E` and integration
logs in `misc/hybrid-qwen-4PGTSG` (ignored by Git).

## FP32 matrix operations

The three shapes are representative of a 256×256 FLUX.2 Klein 4B generation. Each benchmark runs one warmup and reports the median of nine synchronized calls, checking sample outputs against a double-precision dot product. Input and output are FP32; weights are generated in BF16 then widened to the same FP32 values on each backend.

| Projection (rows × input × output) | OpenBLAS FP32, best of 4/8 threads | MX330 resident | MX330 FP32 weight upload | MX330 BF16 upload and widen | MX330 BF16 full round trip | Iris Plus DirectML resident |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 gate (512 × 2560 × 9728) | 144.6 ms | 36.9 ms | 68.6 ms | 55.2 ms | 64.0 ms | 74.5 ms |
| FLUX.2 fused input (768 × 3072 × 27648) | 450.7 ms | 194.0 ms | 304.8 ms | 262.9 ms | 286.7 ms | 640.1 ms |
| FLUX.2 fused output (768 × 12288 × 3072) | 260.9 ms | 82.5 ms | 129.9 ms | 114.9 ms | 127.2 ms | 325.7 ms |

The MX330's full round trip (moving activations and BF16 weights to GPU, widening on-device, running FP32 GEMM, and returning FP32 output) ran **1.6–2.3× faster** than CPU FP32 GEMM on these shapes. The largest projection used ~576 MiB for explicit CUDA buffers. Intel Iris Plus won the Qwen3 projection and lost both FLUX.2 projections with inputs resident, favoring MX330 offload first.

### Reproduce

Use [debug/bench_laptop_gemm.cpp](../debug/bench_laptop_gemm.cpp) (CSV output):

```sh
# CPU probe in Ubuntu WSL
g++ -O3 -march=native debug/bench_laptop_gemm.cpp \
    $(pkg-config --cflags --libs openblas) -o iris-gemm-cpu
OPENBLAS_NUM_THREADS=4 ./iris-gemm-cpu 9
OPENBLAS_NUM_THREADS=8 ./iris-gemm-cpu 9
```

```bat
:: Windows GPU probes (x64 Visual Studio Developer Command Prompt)
nvcc -O3 -std=c++17 -arch=sm_61 -x cu debug\bench_laptop_gemm.cpp -lcublas -o iris-gemm-cuda.exe
iris-gemm-cuda.exe 9
cl /nologo /O2 /std:c++17 /EHsc /DIRIS_BENCH_DIRECTML debug\bench_laptop_gemm.cpp /Fe:iris-gemm-intel.exe /link d3d12.lib dxgi.lib directml.lib
iris-gemm-intel.exe 9
```

(On Visual Studio 2026 with CUDA 12.4, NVCC required `-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`.)

---

## Native Windows versus WSL2 transfer latency

The same `sm_61` cubin ran through the CUDA driver API on both Windows and Ubuntu WSL2. Using a 64 MiB pinned host buffer and device allocation (range of two run medians, OS order reversed in the second run; 101 small copies and 15 large copies after warmup):

| Pinned CUDA copy | Native Windows | Ubuntu WSL2 |
|---|---:|---:|
| 4 KiB host → device | 15–16 µs | 62–77 µs |
| 4 KiB device → host | 13–14 µs | 44–65 µs |
| 64 MiB host → device | 2.99–3.03 GB/s | 3.02 GB/s |
| 64 MiB device → host | 3.15–3.19 GB/s | 3.11–3.14 GB/s |

Sustained PCIe bandwidth (~3.0–3.2 GB/s) matches across native Windows and WSL2, while native Windows has ~4× lower small-copy launch latency. Keep WSL checkpoints on the Linux ext4 filesystem to avoid Windows-mount I/O overhead.

A Windows UCRT64 GCC syntax check on the generic C sources found three blocking files for a native Windows build: `iris_safetensors.c` (`sys/mman.h`), `linenoise.c` (POSIX console), and `terminals.c` (`mkstemps`).

---

## First WSL offload implementation and full-image baseline

The historical `make cuda-offload` target built the OpenBLAS pipeline with selective CUDA offload. Originally, it offloaded mapped BF16 projections with at least 256 rows and ~2.15B MACs within a 640 MiB default explicit workspace limit and a 32 MiB pinned host staging buffer. For the current build, see [unified CUDA](#unified-cuda-on-the-mx330).

```sh
cuda_root="$HOME/iris-lite-laptop/cuda12-root/usr/local/cuda-12.4"
export LD_LIBRARY_PATH="$cuda_root/lib64:/usr/lib/wsl/lib"
make cuda-offload CUDA_HOME="$cuda_root" NVCC="$cuda_root/bin/nvcc"
```

### Standalone offload dispatch check (`bench_laptop_gemm.cpp` with `-DIRIS_BENCH_OFFLOAD`)

```sh
g++ -O3 -march=native -DIRIS_BENCH_OFFLOAD debug/bench_laptop_gemm.cpp \
    iris_kernels.o iris_cuda_offload.o -L"$cuda_root/lib64" \
    -lcublas -lcudart -lopenblas -o /tmp/iris-gemm-offload
OPENBLAS_NUM_THREADS=8 /tmp/iris-gemm-offload 5
OPENBLAS_NUM_THREADS=8 IRIS_CUDA_OFFLOAD=0 /tmp/iris-gemm-offload 5
OPENBLAS_NUM_THREADS=8 IRIS_CUDA_OFFLOAD_MIB=64 /tmp/iris-gemm-offload 5
```

| Projection | MX330 in WSL | OpenBLAS in same binary |
|---|---:|---:|
| Qwen3 gate | 63.7 ms | 286.3 ms |
| FLUX.2 fused input | 299.2 ms | 891.9 ms |
| FLUX.2 fused output | 128.4 ms | 416.9 ms |

Peak explicit device workspace was 446 MiB across 18 projections; a 64 MiB limit forced OpenBLAS fallback.

### First 256×256 full-image baseline (`ba4a548`, 2026-11-29)

FLUX.2 Klein 4B distilled, 256×256, four steps, seed 123, prompt `"A red apple on a wooden table"`, mmap weights, 8 OpenBLAS threads:

| Run | Wall time | Text encoding | Denoising | Decode | Peak process RSS | Peak CUDA workspace |
|---|---:|---:|---:|---:|---:|---:|
| MX330 offload | 118.24 s | 22.5 s | 83.76 s | 8.6 s | 9.97 GiB | 446 MiB |
| CPU OpenBLAS | 192.42 s | 30.0 s | 147.46 s | 11.4 s | 9.79 GiB | — |
| MX330 offload repeat | 111.59 s | 13.9 s | 86.24 s | 8.4 s | 9.97 GiB | 446 MiB |

Offload completed 579 CUDA projections and cut wall time by **39–42%** vs. CPU (mean absolute RGB diff 0.0030/255, max 1/255). The repeat spent 65.18 s in single blocks (38.66 s in the two large projections, 20.47 s in CPU attention).

---

## Resolution and thread scaling (256×256 and 384×384)

Measured 2026-11-30 (`7d979ff`) with the same checkpoint, prompt, seed, and 4 steps; `nvidia-smi` sampled ~500 ms intervals:

| Resolution | BLAS threads | Wall | Text encode | Denoise | Decode | Peak RSS | Peak CUDA workspace | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256×256 | 8 | 123.75 s | 20.6 s | 89.78 s | 8.4 s | 9.97 GiB | 446 MiB | 493 MiB |
| 384×384 | 8 | 161.79 s | 15.0 s | 121.57 s | 22.3 s | 10.45 GiB | 483.5 MiB | 531 MiB |
| 384×384 | 4 | 136.07 s | 16.2 s | 97.67 s | 18.1 s | 10.61 GiB | 483.5 MiB | 531 MiB |
| 256×256 | 4 | 102.19 s | 13.9 s | 75.34 s | 8.1 s | 9.97 GiB | 446 MiB | 493 MiB |

Single-block breakdown:

| Resolution | BLAS threads | Single-block input proj | Single-block output proj | Single-block CPU attention |
|---|---:|---:|---:|---:|
| 256×256 | 8 | 26.47 s | 13.85 s | 19.46 s |
| 384×384 | 8 | 32.87 s | 15.32 s | 34.81 s |
| 384×384 | 4 | 36.07 s | 14.68 s | 20.49 s |
| 256×256 | 4 | 28.02 s | 12.25 s | 13.68 s |

Using **4 OpenBLAS threads** reduced denoising by 16% at 256×256 and 20% at 384×384 (primarily by reducing CPU thread contention in attention), becoming the standard laptop baseline setting.

---

## CUDA projection phase breakdown

Scratch instrumentation on the 80 single-block calls per image (20 blocks × 4 steps) with 4 BLAS threads (note: host staging can overlap device work and event timing adds overhead):

| Resolution | Projection | Call wall | Host weight staging | Activation upload | Weight upload | BF16 widening | FP32 SGEMM | Output readback |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 256×256 | Fused QKV + MLP | 27.74 s | 4.72 s | 0.27 s | 4.46 s | 0.93 s | 15.88 s | 2.51 s |
| 256×256 | Output | 12.37 s | 2.22 s | 1.07 s | 1.97 s | 0.42 s | 6.84 s | 0.30 s |
| 384×384 | Fused QKV + MLP | 35.28 s | 5.29 s | 0.38 s | 4.50 s | 0.94 s | 21.67 s | 3.69 s |
| 384×384 | Output | 14.89 s | 2.04 s | 1.63 s | 1.99 s | 0.42 s | 8.92 s | 0.40 s |

At 384×384, SGEMM accounted for ~31 s, weight staging/upload ~14 s, BF16 widening ~1.4 s, and CPU attention 20.5 s—motivating GPU attention and lower-bit weights.

---

## Double-buffered weight upload (Dropped)

Tested allocating a second 32 MiB pinned host staging buffer (`e09f97b`, 384×384, 4 OpenBLAS threads, 4 steps) to overlap CPU staging with H2D copies, signaled by a CUDA event:

| Host staging | Wall | Denoise | Two large single-block projections | Single-block CPU attention | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Single buffer | 128.66 s | 93.78 s | 50.46 s | 17.29 s | 10.28 GiB | 531 MiB |
| Double buffer | 144.20 s | 106.79 s | 49.27 s | 24.60 s | 10.45 GiB | 537 MiB |
| Double buffer | 133.21 s | 97.56 s | 49.15 s | 22.51 s | 10.50 GiB | 531 MiB |
| Single buffer | 143.12 s | 104.72 s | 53.05 s | 21.39 s | 10.50 GiB | 531 MiB |

Double buffering saved an average of **2.54 s** in the two projections, swamped by end-to-end variance in CPU attention. **Decision:** Dropped; kept the single 32 MiB pinned staging buffer.

---

## Two, three, and four denoising steps

Tested at 512×512 with 4 OpenBLAS threads, the default shifted schedule, and precomputed FP32 embeddings. FP32 already used resident single blocks, and expanded INT8 used separate projections. Both paths predated double-block residency and across-block chaining.

| Prompt and precision | 4 steps wall / denoise | 3 steps wall / denoise | 2 steps wall / denoise |
|---|---:|---:|---:|
| Bookshop (seed 56), FP32 | 103.94 / 92.47 s | 80.02 / 68.42 s | 64.77 / 50.92 s |
| Bookshop (seed 56), expanded INT8 | 76.05 / 65.94 s | 59.72 / 46.00 s | 42.37 / 31.34 s |
| Violin maker (seed 914), expanded INT8 | 76.15 / 64.50 s | 63.20 / 52.37 s | 43.34 / 32.26 s |
| Still life (seed 123), expanded INT8 | 74.18 / 60.42 s | 57.26 / 46.38 s | 47.26 / 32.47 s |

Across the three INT8 prompts, mean wall time fell **20.4%** at 3 steps (60.06 s) and **41.3%** at 2 steps (44.32 s), at identical sampled GPU peaks (599 MiB INT8, 655 MiB FP32) and RSS (7.88–8.24 GiB INT8, 10.08–10.94 GiB FP32). Bookshop `OPEN` text stayed legible at all counts; 2 steps softened fine detail and 3 steps is a candidate for faster generation (tested on one seed per prompt).

Archive: `~/iris-lite-laptop/flux2-fewer-steps.oi2vJ5`.

---

## Alternative Quality schedules at two and three steps

**Decision (2026-12-23).** Keep the default FLUX.2 schedule. Moving
the second evaluation earlier brought both scenes closer to four-step
output in pixel space, but introduced visible defects in the portrait
at three steps and weakened the shop lettering at two.

A scratch hybrid CUDA build of `4fe35de` changed only the interior
times returned by `iris_schedule_flux`. Quality ran at 512×512 on the
MX330 with four OpenBLAS threads, saved 128-row prompt embeddings and
TAEF2. We used the [raincoat and shop prompts](#one-step-klein-on-the-mx330)
with seeds 831 and 122. The four-step images and default three-step
shop came from the [block reuse controls](block-residency-and-chaining.md#reusing-block-corrections-across-steps).
The scratch build reproduced the default three-step portrait byte for byte.

Euler sampling starts at t = 1 (noise) and finishes at 0. Higher times
come earlier. Each step evaluates the whole transformer at its starting
time. The four-step reference used 1 → 0.95808542 → 0.88398182 →
0.71749657 → 0. The tables omit 1 and 0 and report mean absolute RGB
difference from the four-step PNG on a 0–255 scale. A dash means untested.

| Three steps | Second evaluation | Third evaluation | Portrait | Shop |
|---|---:|---:|---:|---:|
| Default | 0.93883032 | 0.79325998 | 22.08 | 23.62 |
| Earlier second pass | 0.95808542 | 0.79325998 | 16.03 | 20.05 |
| Halfway | 0.94846 | 0.79325998 | 18.94 | 20.43 |
| Later last pass | 0.93883032 | 0.71749657 | 21.32 | 23.80 |
| Omit the third of four evaluations | 0.95808542 | 0.71749657 | 18.17 | 23.76 |
| Wider spacing | 0.91 | 0.68 | 27.08 | — |

Using the four-step second evaluation alone produced the lowest error
on both prompts. The shop kept a readable “BLOOM”, but one pupil in the
portrait almost disappeared. A halfway adjustment partly restored it.
Moving only the final evaluation changed coat texture and contrast with
little effect on the overall error.

| Two steps | Second evaluation | Portrait | Shop |
|---|---:|---:|---:|
| Default | 0.88543963 | 30.92 | 35.04 |
| Earlier | 0.92 | 28.65 | 30.13 |
| Last three-step time | 0.79325998 | 36.27 | — |
| Last four-step time | 0.71749657 | 38.75 | — |

At 0.92 the smile returned, but the first letter on the shop sign faded.
Against the default **three-step** images, the two-step errors also fell
from 23.31 to 20.15 for the portrait and 28.34 to 23.24 for the shop.
Later second evaluations exaggerated the magenta light on the umbrella
and softened the face.

**Cost.** The new runs used one full CUDA chain per step, 363 MiB
sampled peak VRAM and about 4.14 GiB peak RSS. Transformer pages were
warm, WSL swap counters stayed flat and median active GPU clocks were
1,708–1,733 MHz. Three steps took 15.70–16.45 s of denoising except
for the halfway portrait (20.18 s). Two steps took 9.70–13.03 s.
Average sampled GPU utilization fell to 62–63% on the slow halfway
portrait and two-step shop runs. Each schedule ran once per tested scene.
No speed advantage at a fixed step count can be inferred from these times.

Scratch patch, PNGs, commands and measurements are in
`~/iris-lite-laptop/grids.bYYp8S` on WSL.

### Three-step schedules for previews and finished images

**Validation (2026-12-23).** The earlier second evaluation is a promising
standalone three-step option for matching four-step composition.
For an interactive preview that may continue to four steps, prefer
the existing clean prediction. Keep the current defaults.

We kept the two single changes from the [first schedule trial](#alternative-quality-schedules-at-two-and-three-steps)
fixed before testing four new subjects. Each subject used a single seed
and one saved 128-row embedding for all runs. We used the same scratch
binary, 512×512 Quality, TAEF2 and four OpenBLAS threads on the MX330.
The four-step control also saved clean predictions via
[`--save-predictions`](../README.md#saving-intermediate-images).
Each prediction used work from the ongoing four-step run.

- **Default** evaluated at 1, 0.939 and 0.793 (times rounded).
- **Earlier second** moved only the second evaluation to 0.958. This
  shares the first two evaluations with four steps. The next Euler
  update goes to 0.793 instead of 0.884, so finishing on the original
  four-step path requires branching after the second evaluation.
- **Later last** moved only the last evaluation to 0.717. It keeps the
  first two evaluations of the default three-step run.

**Composition.** We averaged each 16×16 patch of the 512×512 image,
then measured mean absolute RGB difference from the four-step image on
the resulting 32×32 grid. Lower is closer in layout and color. The score
can also change with lighting, even when objects stay put.

| Subject and seed | Default | Earlier second | Later last | Prediction 2 | Prediction 3 |
|---|---:|---:|---:|---:|---:|
| Café portrait, 2731 | 14.90 | 5.60 | 13.56 | 13.42 | 7.45 |
| Venetian courtyard, 6083 | 8.81 | 7.14 | 9.18 | 15.14 | 7.05 |
| Fox, 4357 | 5.84 | 5.37 | 5.41 | 14.86 | 7.30 |
| Amalfi poster, 9751 | 10.32 | 6.74 | 9.85 | 15.39 | 6.87 |
| **Mean** | **9.97** | **6.21** | **9.50** | **14.70** | **7.17** |

Moving the second evaluation earlier reduced mean error by 38% versus
three default steps. The direction held in all four cases, including
with a coarser 16×16 grid. The largest change was the café portrait.
The earlier pass recovered a background diner where the default image
had a lamp. On the poster it recovered the size and position of the red
boat. The fox barely moved. The courtyard recovered the peaked stonework
over the door.

The built-in third prediction was a close alternative, especially for
the courtyard and poster. If users want to continue, it leaves just
one transformer evaluation. A separate three-step preview followed
by a fresh four-step run costs seven evaluations. Sharing the prefix
could reduce that to five but would require new sampler state handling.

**Detail.** We inspected the images at native resolution. As a secondary
check we averaged absolute differences between adjacent luminance values
horizontally and vertically. This measures local contrast, which includes
grain and artifacts.

Moving the last evaluation later increased local contrast by 2.1%,
3.3%, 3.7% and 1.6% in table order. Beard hairs and fox fur looked
more distinct. The courtyard difference was subtle. The title stayed
legible, but a dark mark on the water became an extra boat. This is
weak evidence for a general detail advantage.

**Cost and limits.** Across 16 runs, sampled VRAM peaked at 363 MiB
and RSS at 4.14–4.15 GiB. Median transformer time was 15.71 s over the
12 three-step runs and 20.26 s over the four controls. This excludes
text encoding, image decoding and the cost of saving predictions.
The four-step denoising timer includes those extra decodes. Transformer
pages were warm and WSL swap counters stayed flat. Each subject used
one seed, schedules ran in a fixed order and laptop load varied. Small
timing differences between three-step variants are inconclusive.

Scratch binary, prompts, patch, logs and images are in
`~/iris-lite-laptop/validate.NH3HGW` on WSL.

### Quality preset integration

The [experimental presets](../README.md#three-step-quality-presets) use
the current resolution's three- and four-step grids. `--composition`
copies the second evaluation from four steps and `--detail` copies the
last. Both require Quality and three steps. The shared FLUX.2 selector
covers prompt input, saved embeddings, external noise and references.

On the MX330 hybrid build, the café portrait (512×512, seed 2731,
saved 128-row embedding, TAEF2) reproduced the validation PNGs byte
for byte for both presets and the default three-step schedule.
The first two saved composition predictions also matched those of the
four-step control exactly. This verifies the common prefix. Resuming
from an alternate schedule remains outside the CLI.

`make test-schedules` checked grid selection at four token counts
and rejected invalid preset combinations. CLI checks covered Fast,
step counts, conflicting flags and interactive toggling. A 256×256
interactive edit with `!detail` saved two predictions and the final
image. Edit quality was not compared across schedules. All six
prediction samplers and the three original checkpoint regression
cases passed. Logs and outputs are in `~/iris-lite-laptop/presets.FDobsk`.

---

## End-to-end baseline before compact checkpoints

Measured on the MX330 with the WSL2 CUDA 12.4 hybrid build at `52938b0`.
Both modes used FLUX.2 Klein 4B distilled, 512×512, four steps, seed 56,
four OpenBLAS threads, and the original bookshop prompt.

> A straight-on documentary photograph of a rainy city street at dusk, with a centered green neon sign that says OPEN above the entrance of a small bookshop. Its letters are clear and readable. Warm light, puddle reflections, wet brick, no people.

The full-quality path streamed the original BF16 weights for FP32
computation. Expanded INT8 used the existing `--double-mlp` sidecar
for the single-block projections and double-block MLPs. Both modes
encoded the prompt, denoised, decoded the image, and wrote a PNG in a
fresh CLI process. After a one-step warm-up per mode, the benchmark ran
in FP32, INT8, INT8, FP32 order with the default CUDA schedules. The
verbose traces verified resident single-block chaining and packed
attention. The INT8 traces also verified both transposed projections.

| 512×512 run | Encode | Denoise | Decode | Wall | Peak process RSS | Sampled VRAM, denoise / full run |
|---|---:|---:|---:|---:|---:|---:|
| FP32 1 | 15.7 s | 84.27 s | 11.2 s | 116.89 s | 10.63 GiB | 603 / 603 MiB |
| Expanded INT8 1 | 16.1 s | 33.34 s | 11.8 s | 67.16 s | 7.93 GiB | 439 / 599 MiB |
| Expanded INT8 2 | 16.7 s | 33.22 s | 12.0 s | 68.15 s | 7.93 GiB | 439 / 599 MiB |
| FP32 2 | 17.1 s | 86.49 s | 11.3 s | 121.57 s | 10.39 GiB | 603 / 603 MiB |

FP32 averaged **119.23 s** wall and **85.38 s** denoising. Expanded INT8
averaged **67.66 s** wall and **33.28 s** denoising, a **43%** wall-time
reduction and **61%** denoising reduction. The single blocks averaged
65.37 s in FP32 and 19.82 s in INT8. The images were byte-identical across
repeats within each precision mode. The INT8 PNG also matched the earlier
attention benchmark that loaded the saved bookshop embeddings.

Median active GPU clocks were 1,695–1,708 MHz and run median Windows CPU
activity was 19–27% during denoising. WSL recorded about 122 MiB of
swap-out during denoising in the second FP32 run. Each of the other
denoising windows recorded less than 3 MiB of swap-out.

For the same bookshop prompt, the earlier expanded INT8 build measured
**94.99 s wall** and **67.84 s denoising**. The current build reduced
those to **67.66 s** and **33.28 s**, reductions of about **29%** and
**51%**, respectively. The earlier saved-embedding FP32 run took **92.47 s** in
denoising, compared with **85.38 s** now. [Earlier expanded INT8 run](quantization.md#four-step-flux2-gguf-comparison) · [Earlier FP32 denoising](#two-three-and-four-denoising-steps)

One additional run per mode at 640×640 kept the same prompt and four-step
schedule. At 2,112 tokens the long-sequence tile and cached softmax were
active in all 100 attention calls. Both runs chained all four steps.

| 640×640 run | Encode | Denoise | Decode | Wall | Peak process RSS | Sampled VRAM, denoise / full run |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 17.5 s | 105.02 s | 27.6 s | 157.47 s | 10.83 GiB | 677 / 685 MiB |
| Expanded INT8 | 16.5 s | 47.44 s | 28.0 s | 97.76 s | 7.39 GiB | 557 / 685 MiB |

The 640×640 figures are a spot check. Active GPU clocks had a median of
1,695 MHz in both runs. The share of denoising samples above 50% GPU
utilization was 96.6% in FP32 and 84.9% in INT8. WSL recorded about
50 MiB of swap-out during FP32 denoising and about 1 MiB during INT8
denoising. Peak process RSS counts resident pages of mapped weights at
the time of peak usage and can vary with paging.

Commands, logs, resource samples, and PNGs are in
`~/iris-lite-laptop/flux2-pre-quant-baseline.MvKUqr`. The 640×640 runs are
in its `long` subdirectory.

---

## One-step Klein on the MX330

[EPFL VITA's RDM checkpoint](https://huggingface.co/epfl-vita/flux2-klein-1step-rdm/tree/1958ff2cfa9fc3bbab930a121dd0eb920bf6cc12)
is a separately trained transformer. Selecting `--steps 1` on ordinary
Klein produced a smeared face and an indistinct storefront. RDM recovered
facial features and shop details in one step. The two-step Quality
previews were closer to the framing and object placement of the four-step
results on these two prompts.

### Setup

The scratch hybrid CUDA build used `c1c2fac`, four OpenBLAS threads,
512×512 and TAEF2 throughout. The original source SHA-256 was
`bc2d793ef21301c9f8a46e1c78bdb39a5d203e9604e664c1507652c4c3ffe8a1`.
The [Diffusers conversion](https://github.com/huggingface/diffusers/blob/main/scripts/convert_flux2_to_diffusers.py)
splits ten double-block QKV matrices and swaps the final modulation
halves. The scratch converter checked all 149 source tensors against
the 169 expected BF16 tensors and sampled bytes at the start, middle
and end of each output tensor.

The [reference encoder](https://github.com/vita-epfl/RDM/blob/7a61caebf5f3beb6f16801070dfd052b9000c9f7/rdm/representation/flux_text_context.py)
uses 48 rows including the Qwen3 chat template, with thinking disabled,
right padding and hidden states 9, 18 and 27. The
[generator](https://github.com/vita-epfl/RDM/blob/7a61caebf5f3beb6f16801070dfd052b9000c9f7/rdm/representation/generators/flux_generator.py)
takes one Euler step from 1 to 0 without CFG. We checked these settings
against the source. We used local BF16 Qwen3 and Iris sampling, with
no numerical comparison to the upstream Python pipeline. After the BF16
checks, `iris-quantize --compact-attention` packed 100 RDM matrices
into a 4,074,429,521-byte transformer file. It reused Quality's INT8
Qwen3. Model storage is effectively the same as Quality for a standalone
bundle. Installing both requires the additional transformer.

The ordinary BF16 and RDM BF16 runs shared identical 48-row embeddings.
Quality used its normal 512 rows. The scratch build also admitted CUDA
projections with 48 rows, input width ≥ 2560 and output width ≥ 1024.
With the normal cutoff, BF16 prompt export took 42–58 s and the five
double blocks took 11.6–15.2 s on ordinary Klein. The exception brought
export to 6.8–8.2 s and restored GPU residency for all five blocks
(3.6–4.9 s). On both seeds the schedule change altered RGB values by
at most one level with fixed embeddings. The 48-row exception applies
only to the experimental binary.

### Results

- Seed 831, 37 tokens including template. “A woman in a yellow raincoat holding a transparent umbrella at a night market, candid portrait, rain and pink neon reflections.”
- Seed 122, 40 tokens including template. “A corner flower shop with a green sign that reads BLOOM, red flowers in silver buckets, a bicycle outside, sunny street photograph.”

Each cell below gives CLI wall time with a saved FP32 embedding, including
model loading, decoding and PNG output. VRAM is sampled every 200 ms.

| Model | Steps | Portrait | Shop | Peak VRAM |
|---|---:|---:|---:|---:|
| Quality | 4 | 36.75 s | 32.80 s | 439 MiB |
| Quality | 2 | 20.01 s | 17.08 s | 439 MiB |
| Quality | 1 | 10.52 s | 9.53 s | 439 MiB |
| Ordinary Klein BF16, 48 rows | 1 | 19.90 s | 16.55 s | 543 MiB |
| RDM BF16 | 1 | 20.98 s | 17.13 s | 543 MiB |
| RDM with Quality INT8 recipe | 1 | 7.87 s | 9.79 s | 345 MiB |

The ordinary control runs overlapped the checkpoint download. A repeat
of the INT8 RDM shop run took 7.88 s and produced the same PNG. Treat
the timings as spot checks. The first fresh portrait runs took 44.90 s
for Quality and 13.76 s for INT8 RDM. We repeated the pair after the
download, with both models encoding the prompt in a new CLI process.

| Fresh portrait repeat | Encode | Denoise | Wall | Peak process RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|
| Quality, four steps | 8.6 s | 32.78 s | 42.74 s | 4.19 GiB | 439 MiB |
| INT8 RDM, one step | 3.2 s | 5.94 s | 11.11 s | 4.15 GiB | 345 MiB |

Median active GPU clocks were 1708 MHz in both repeats. WSL recorded
no swap-in and about 1.2 MiB of swap-out across the pair and the shop
repeat. Each fresh portrait matched its saved-embedding PNG byte for
byte. The speedup includes both the shorter context and fewer steps.
The BF16 RDM runs with saved prompts peaked at 7.02–7.55 GiB RSS.

Both RDM variants kept the raincoat, umbrella and pink lighting,
but changed the face, gaze and hand position. Both showed two bicycles
and a garbled sign. Four-step Quality showed one bicycle and also
misspelled the sign. Use RDM as a candidate for fast independent drafts.
The 48-row limit and changed composition matter for a preview workflow.

The original WSL experiment in `~/iris-lite-laptop/flux2-rdm.kohqVJ`
used a scratch launcher and temporary weights. The measurements and
PNGs remain archived. To run compact RDM now, use [Fast](models.md#iris-lite-fast)
with the stock CLI.

### RDM prompt and resolution checks

Four additional prompts used the same INT8 RDM prototype and stock
two-step Quality. Both used TAEF2, 512×512 and fresh prompts. The
times include encoding, denoising, decoding and PNG output in a new
CLI process. Both models used the same seed within each pair.

| Prompt | Seed | RDM | Quality | What changed |
|---|---:|---:|---:|---|
| Watercolor | 294 | 11.17 s | 25.16 s | Both captured the snowy square, yellow tram, umbrellas and tower. RDM placed a pedestrian directly in front of the tram. |
| Poster | 608 | 10.84 s | 25.90 s | RDM showed three books as requested. Quality showed two. Both kept the colors and crescent moon. |
| Tea | 731 | 13.75 s | 25.75 s | Both put two blue cups to the left of the pot. Only Quality showed a spout. |
| Violin | 416 | 11.31 s | 25.23 s | Both showed three hands and a malformed bow. |

- Watercolor of a yellow tram crossing a snowy European square at dusk, people with umbrellas, warm shop windows and a church tower.
- A flat vector poster of a black cat sitting on three stacked books, a white crescent moon above it, solid orange background.
- Exactly two blue cups to the left of one red teapot on a bare white table, soft studio photograph, no other objects.
- Close photograph of a violinist playing on stage, left fingertips on the strings, right hand holding the bow, both hands visible.

Median wall time across these four pairs was **11.24 s for RDM** and
**25.49 s for Quality**. Sampled VRAM peaked at 345 and 439 MiB,
respectively. Peak process RSS was 4.15–4.16 and 4.19 GiB. We repeated
the violin pair on mains power after starting on battery. Both PNGs
matched the battery runs byte for byte. Only mains timings appear above.
Median active GPU clocks were 1708–1721 MHz and WSL swap-out stayed
below 7 MiB per run. These are spot checks with one timed run per cell.

Two additional RDM seeds tested specific failures. Seed 732 restored
the teapot spout but lost the handle. Seed 417 showed two hands, neither
holding the bow. The watercolor and poster make RDM promising as a fast
standalone option. Check object geometry and hand placement before
choosing an image for final use.

All four prompts fit in 38–39 tokens including the 12-token chat
template. As a separate tokenizer check, two 62-token requests ending
in different teapot colors yielded identical first 48 tokens. An RDM
preset should warn when truncation would drop part of the prompt or
template.

The raincoat prompt used the original saved 48-row embedding and seed
831. The 512×512 baseline comes from the earlier run. Changing the
latent dimensions changes the noise pattern even with the seed fixed.

| RDM INT8 | Denoise | Wall | Peak process RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|
| 384×384 | 4.60 s | 5.95 s | 4.11 GiB | 255 MiB |
| 512×512 | 6.18 s | 7.87 s | 4.12 GiB | 345 MiB |
| 768×768 | 11.93 s | 14.15 s | 4.16 GiB | 605 MiB |

All sizes retained the yellow raincoat and neon reflections. The 768×768
image showed individual raindrops and more fabric detail, with a break
in the umbrella shaft across the face. The 384×384 hands merged. All
sizes kept five double blocks and the chain of 20 single blocks on
CUDA. One seed per size establishes that these paths ran on the MX330.
Use 512×512 as the starting point for further quality checks.

The same WSL experiment directory holds `eval.sh`, `mains.sh`,
`alternate.sh`, `checktokens.sh`, the PNGs and per-run resource logs.

### Fast geometry at three resolutions

On 2026-12-26 the shipped Fast checkpoint repeated the tea (731) and
violin (416) prompts above with one step, TAEF2, four OpenBLAS threads
and saved 48-row embeddings. Tea ran in ascending size order and violin
in descending order. Changing size changes the noise even at a fixed seed.

| Square side | Tea wall | Violin wall | Sampled peak VRAM | What changed |
|---|---:|---:|---:|---|
| 384 | 6.62 s | 8.46 s | 255 MiB | Cups overlap almost completely. Hands and bow cross the violin incorrectly. |
| 512 | 9.85 s | 9.84 s | 345 MiB | Two clear cups but no spout. The violinist has three hands. |
| 768 | 15.93 s | 14.57 s | 605 MiB | Two cups and a spout but a malformed handle. The violinist has extra bow-like lines and misplaced hands. |

Keep 512 as the default. Consider 384 for rough previews and 768
for detail when geometry is easy to check. All six runs kept the five
double blocks and single-block chain on CUDA. Median active GPU clocks
were 1708–1721 MHz on AC with no WSL swap I/O. These are single-run
visual checks. Windows CPU load reached 67% in a spot check and the
384 violin GPU samples had a 1.21 s gap. Avoid inferring precise speed
ratios. Logs, images and `fast.sh` are in `~/iris-lite-laptop/quick-check.V3Fd5r`.

## Native Quality generation at 512, 768 and 1024

On 2026-12-24, the hybrid CUDA build at `4a3c9b8` kept the full
single-block chain and TAEF2 decode on the MX330 through 768×768.
At 1024×1024, setting `IRIS_CUDA_OFFLOAD_MIB=1024` restored both
and saved 73.77 s (37%) over the default 640 MiB budget.

| Square side | Workspace cap | Workspace peak | Sampled VRAM | Peak RSS | Denoising | TAEF2 | Wall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 640 MiB | 314.0 MiB | 363 MiB | 4.14 GiB | 21.33 s | 0.6 s GPU | 23.58 s |
| 768 | 640 MiB | 572.8 MiB | 621 MiB | 4.19 GiB | 43.07 s | 1.4 s GPU | 46.81 s |
| 1024 | 640 MiB | 588.5 MiB | 637 MiB | 5.37 GiB | 170.70 s | 24.8 s CPU | 197.59 s |
| 1024 | 1024 MiB | 935.0 MiB | 983 MiB | 4.26 GiB | 120.61 s | 2.5 s GPU | 123.82 s |

Each row used a fresh process, Quality, four default steps, four OpenBLAS
threads, seed 2731 and the same saved 128-row café portrait embedding.
Wall time includes loading the saved embedding, model setup and PNG output.
It excludes Qwen3 encoding and warming the transformer in the OS page cache.
The laptop ran on AC with no WSL swap activity. Sampling every 200 ms
showed median active SM clocks of 1708–1733 MHz and a maximum of 72 °C.
These are single runs. The 512 PNG matched the earlier four-step result
byte for byte. Changing dimensions changes the noise grid even at a fixed seed.

| Side / cap in MiB | Total tokens | Single blocks | Double blocks | GPU chains | Packed Q/K calls | Cached softmax calls |
|---|---:|---:|---:|---:|---:|---:|
| 512 / 640 | 1152 | 12.06 s | 8.24 s | 4/4 | 100/100 | 0/100 |
| 768 / 640 | 2432 | 27.58 s | 14.27 s | 4/4 | 100/100 | 100/100 |
| 1024 / 640 | 4224 | 137.02 s | 32.19 s | 0/4 | 0/100 | 0/100 |
| 1024 / 1024 | 4224 | 85.64 s | 32.92 s | 4/4 | 0/100 | 0/100 |

At 1024 the resident single-block path needs 935 MiB. The three
full-resolution FP32 feature buffers for TAEF2 alone take 768 MiB.
With the smaller cap, individual projections and tiled attention still
ran on CUDA. All four runs kept all 20 double-block calls resident
and overlapped uploads for 220 panel multiplications. Switching the cap
changed the 1024 image slightly on average (mean absolute RGB difference
3.17 on a 0–255 scale, maximum 155).

Both 1024 runs exceeded the 4096-token cutoff for Q/K packing and
register-cached softmax in [the CUDA backend](../iris_cuda_offload.cu).
The image alone contributes 4096 tokens before adding text.
The [follow-up attention trial](block-residency-and-chaining.md#attention-above-4096-tokens)
tested those kernels above the cutoff at both memory budgets.
The [adaptive workspace](block-residency-and-chaining.md#adaptive-workspace-and-smaller-projection-buffers)
now permits larger allocations automatically when enough VRAM is available.

## Original BF16 and Quality at 1280

On 2026-12-24 the hybrid CUDA build at `7431b63` generated a native
1280×1280 café portrait on the 2 GiB MX330. Both runs used seed 2731,
the same 79-token prompt, four default steps, four OpenBLAS threads,
adaptive workspace sizing and TAEF2. Each model encoded the prompt
separately with its default text context. The saved Quality embedding
matched the earlier resolution study byte for byte.

| Model | Text rows | Encode process | Denoising | Decode | Generation wall | Peak RSS | Sampled VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original BF16 | 512 | 15.79 s | 397.60 s | 4.1 s | 403.01 s | 7.79 GiB | 1,345 MiB |
| Iris Lite Quality | 128 | 7.25 s | 175.77 s | 4.3 s | 181.16 s | 4.34 GiB | 1,043 MiB |

Generation wall time includes loading the saved embedding and writing
the PNG. It excludes text encoding and OS cache warm-up. Both runs kept
four single-block chains and all 20 double blocks resident, with all
100 attention calls tuned. BF16 used 1,296.0 MiB of workspace. Quality
used 994.5 MiB with INT8 row splitting and TAEF2 strips.

These are single runs of the two default configurations. The 2.22×
ratio includes the effects of text length and encoder choice. BF16 and
Quality had 100% and 83% of transformer pages resident after warm-up.
WSL recorded 3 and 668 pages of swap-out respectively, with no swap-in.
Median SM clocks during samples at 80% or higher utilization were
1,708 and 1,607 MHz. Maximum temperatures were 75 and 77 °C. Both
portraits kept the window, glasses, smile and sweater. Framing, beard
texture and eye detail differed.

### Fast outside its training resolution

[EPFL VITA reports training and evaluating the one-step RDM checkpoint at 512×512](https://huggingface.co/epfl-vita/flux2-klein-1step-rdm#caveats).
On 2026-12-25 we repeated the [larger Fast portrait runs](block-residency-and-chaining.md#adaptive-workspace-and-smaller-projection-buffers)
at 512×512 using their shorter prompt, the same saved 48-row embedding
and seed 2731. The 512 run took 8.81 s with 345 MiB sampled VRAM.
The 1280 and 1536 runs took 47.71 and 83.42 s respectively. The 1536
portrait has a third eye and an extra lens. Neither appeared at 512 or
1280. Changing resolution changes the noise grid, so one seed cannot
establish how often these errors occur.

Logs, prompts and samples for the new runs are in
`~/iris-lite-laptop/scale-full.ochriU`.

## Progressive resolution with Quality

On 2026-12-25 a scratch build based on `425790e` changed the latent
resolution once during four Euler steps. The MX330 ran on AC with four
OpenBLAS threads, adaptive CUDA workspace and TAEF2. All tests used
the café portrait, seed 2731 and the same saved 128-row embedding.
Times include loading the embedding, sampling, decode and PNG output.
They exclude Qwen3 and warming the transformer in the OS cache.

The sampler used the initial noise grid of the smaller image and the
four-step schedule of the target size throughout. At the switch, it
unpacked the latent into 32 spatial channels. From the current state
`z`, velocity `v` and time `t`, it estimated the clean endpoint
`z - t*v` and noise endpoint `z + (1-t)*v`. It enlarged the clean
endpoint with bilinear interpolation. For noise, it used the orthonormal
columns of the interpolation matrix's polar factor on both axes, then
added independent Gaussian noise in the remaining directions. It mixed
the endpoints at the next time and repacked the result. No intermediate
VAE pass was needed. The switch took 28–184 ms.

| Output | Steps at smaller + final size | Denoising | Wall | Sampled peak VRAM |
|---|---|---:|---:|---:|
| 384 | Native, 4 | 15.05 s | 17.85 s | 271 MiB |
| 512 | Native, 4 | 19.11 s | 21.33 s | 363 MiB |
| 512 | Native, 3 | 15.08 s | 17.69 s | 363 MiB |
| 384 → 512 | 1 + 3 | 21.79 s | 24.84 s | 363 MiB |
| 384 → 512 | 2 + 2 | 16.79 s | 18.15 s | 363 MiB |
| 384 → 512 | 3 + 1 | 17.72 s | 20.72 s | 363 MiB |
| 384 → 512 | 2 + 2, plain bilinear | 18.72 s | 21.70 s | 363 MiB |
| 512 → 1024 | 2 + 2 | 52.73 s | 56.66 s | 983 MiB |
| 512 → 1024 | 3 + 1 | 38.49 s | 42.34 s | 983 MiB |
| 1024 | [Earlier tuned native, 4](block-residency-and-chaining.md#attention-above-4096-tokens) | 81.64 s | 85.47 s | 983 MiB |

These are single runs. WSL recorded no swap I/O. The 1 + 3 run had
a 1.04 s gap in 200 ms GPU sampling. Step times varied even at the
same size, so small differences at 512 are inconclusive. The 2 + 2
plain control resized the noisy state directly. Its latent RMS fell
to 0.613 versus 0.903 with separate noise handling, and highlights
on the face looked washed out. Native three-step generation remains
a simpler speed option at 512.

At 1024, both splits kept the 512 framing and added visible hair and
beard detail. The eyes, glasses and background person changed. The
3 + 1 split took about half the earlier native time, with the same
peak VRAM. All four chains stayed on CUDA. For comparison, the native
512 PNG matched the earlier sample byte for byte. Adding the separate
[x2plus run](#integrated-2x-upscaling) to 21.33 s gives an estimated
34.90 s and 363 MiB peak across the two processes. Use x2plus when
preserving a finished image matters. Test 3 + 1 on lettering, geometry
and more faces before considering a sampler option. A fixed seed does
not make the native and progressive noise grids identical.

Scratch sources, commands and logs are in
`~/iris-lite-laptop/progressive.mKRju4`. No engine changes shipped.

### Adding a 768 step before 1024

On 2026-12-25 we added a second resolution change to the scratch sampler.
All three splits used the same four-step 1024 schedule, initial 512 noise
and saved 128-row Quality embedding per subject. In 2 + 1 + 1, the first
two evaluations ran at 512, the third at 768 and the last at 1024.
The sampler restored noise at both switches, at times 0.908144 and
0.767200. This changes the added noise as well as the third evaluation's
resolution, so the comparison measures the combined effect.

| Subject and seed | 3 + 1 | 2 + 1 + 1 | 2 + 2 |
|---|---:|---:|---:|
| Café portrait, 2731 | 42.34 s | 44.72 s | 56.66 s |
| Smiling woman holding a blue mug, 1842 | 38.66 s | 49.47 s | 56.21 s |
| Station with a VERONA sign, 6083 | 42.42 s | 46.55 s | 56.85 s |
| Median wall time | 42.34 s | 46.55 s | 56.66 s |

We reused the two earlier café runs and measured seven new images.
All nine runs kept four single-block chains on CUDA, used TAEF2 and
peaked at 983 MiB sampled VRAM and 4.26–4.27 GiB RSS. WSL recorded no
swap I/O. Median active GPU clocks were 1,695–1,708 MHz. These are single
runs with saved text under the same timing convention as above.

- **Café.** The 2 + 2 smile had the most natural tooth shapes. The
  intermediate step left the front teeth quite square.
- **Mug.** One finger looked truncated in 3 + 1. In 2 + 2 a ring appeared
  to hang between two fingers. The 2 + 1 + 1 grip looked more plausible.
- **Station.** All three preserved the arched entrance and shutters.
  The 3 + 1 sign had doubled strokes. Both other splits rendered VERONA
  clearly. The clock numerals were unreliable throughout.

The intermediate step is a promising speed and quality compromise.
One seed per subject is too little to establish a quality ranking.
The same scratch directory contains `more.txt`, `gen211.sh`,
`iris_sample.c`, `switch.h` and `splits-stats.txt`.

### Native 1024 controls for the mug portrait

On 2026-12-25 the stock hybrid build ran the mug prompt at 1024×1024
with Quality, seed 1842, the same saved 128-row embedding, TAEF2,
four OpenBLAS threads and the default schedule for each step count.
The progressive rows below reuse the earlier runs. Wall times exclude
text encoding and OS cache warm-up.

| Sampling | Denoising | Wall time | Sampled peak VRAM |
|---|---:|---:|---:|
| 3 + 1 | 34.94 s | 38.66 s | 983 MiB |
| 2 + 1 + 1 | 45.65 s | 49.47 s | 983 MiB |
| 2 + 2 | 52.31 s | 56.21 s | 983 MiB |
| Native, 3 steps | 61.29 s | 64.89 s | 983 MiB |
| Native, 4 steps | 81.63 s | 85.51 s | 983 MiB |

Both native runs used 935 MiB of CUDA workspace, peaked at 4.26 GiB RSS
and kept every single-block chain on the GPU. Median active GPU clocks
were 1,695 MHz. WSL recorded no swap I/O.

The native smiles looked similar, with more distinct front teeth than
in the progressive 2 + 1 + 1 image. Both native images still showed
unusually rounded fingers around the handle. Neither showed the dangling
ring seen in 2 + 2. Native and progressive runs sample different initial
noise grids at the same seed. The background and grip changed, so this
single example cannot isolate the cause of the anatomical differences.
The logs and PNGs are named `hands-native3` and `hands-native4` in the
same scratch directory.

### Progressive preset integration

On 2026-12-25 the hybrid build repeated the [café portrait](#progressive-resolution-with-quality)
at 1024×1024 with Iris Lite Quality, seed 2731, TAEF2 and four OpenBLAS
threads on AC. Each preset used the same saved 128-row embedding.
Wall time includes PNG output and excludes text encoding and OS cache
warm-up. Each row is a single run.

| Sampling | Width at each step | Denoising | Wall time | Sampled peak VRAM |
|---|---|---:|---:|---:|
| Earlier native control | 1024 → 1024 → 1024 → 1024 | 81.64 s | 85.47 s | 983 MiB |
| `--progressive balanced` | 512 → 512 → 768 → 1024 | 40.76 s | 44.48 s | 983 MiB |
| `--progressive refined` | 512 → 512 → 1024 → 1024 | 52.33 s | 55.98 s | 983 MiB |

Both presets reproduced their respective scratch PNGs byte for byte.
Repeating balanced with `--save-predictions` left the final PNG unchanged.
Both used 935 MiB of CUDA workspace and peaked at 4.26 GiB RSS.
All four single-block chains and 20 double blocks kept their intermediate
states on CUDA. Each run used panel matrix multiplication for 220 INT8
projections. WSL recorded no swap I/O. The full-size
step still sets peak VRAM. Native sampling remains the default.

The [presets](../README.md#progressive-resolution) also support distilled
BF16 Klein 4B and edits. Only the target grid changes size. A separate
two-reference Quality check at 320×256 saved predictions at widths
160, 160 and 240, and updated step images at 160, 240 and 320.
Lanczos enlarged the final image to 640×512. This checked dimensions
and workflow compatibility. Reference fidelity still needs review.

Logs and images are in `~/iris-lite-laptop/progressive-merge.XiwGT8`.

### Choosing a progressive finish

On 2026-12-25 the MX330 repeated the [preset integration](#progressive-preset-integration)
portrait with `--progressive preview`, seed 2731 and a 1024×1024 target.
The hybrid build used Iris Lite Quality, TAEF2, four OpenBLAS threads,
the saved 128-row embedding and a warm transformer file on AC. The test
measured from process launch until the temporary PNG was available and
the decision prompt appeared, polling every 20 ms. It checked the PNG,
waited one second, then sent the choice on stdin.

| Choice | Preview ready | Wall including pause | Transformer calls | Saved output |
|---|---:|---:|---:|---|
| Balanced | 11.22 s | 45.90 s | 4 | 1024×1024 |
| Refined | 11.00 s | 55.86 s | 4 | 1024×1024 |
| Save | 11.02 s | 12.24 s | 2 | 512×512 |
| Discard | 12.58 s | 13.85 s | 2 | None |

Median time to preview was 11.12 s. Fresh text encoding and cold model
loads add time. WSL recorded no swap I/O. Each choice ran once. Small
differences between these timings and earlier runs are inconclusive.
Both final PNGs matched their uninterrupted controls byte for byte.
All four temporary previews and the kept PNG matched the earlier
step-2 prediction. Each temporary file disappeared after the choice.

The sampler retains the current latent and velocity while the callback
runs. Both finishes use the same target schedule through step 2.
The selected resize consumes fresh noise only after the callback returns.
Verbose denoising times exclude the decision callback, including preview
decoding. Wall times include it. There is no on-disk resume state.

An interactive `!explore` check at 192×160 kept the first prediction
and discarded the second seed. Only one reference was registered and
`!save` produced a 96×80 PNG. The deterministic sampler tests also
compared both finishes with zero, one and two references. The 1024
image comparisons above used text only.

Logs and checks are in `~/iris-lite-laptop/progressive-preview.qMPiQF`.

### Rectangular generation and high-resolution edits

On 2026-12-26 the MX330 ran four spot checks on AC with four OpenBLAS
threads and the hybrid CUDA build. Each generation used Quality, four
steps, TAEF2, fresh prompt encoding (128 rows) and a warmed transformer
file. Wall time includes PNG I/O. The standalone x2plus run used the
saved Refined café portrait from the [preset comparison](#progressive-preset-integration).

| Workflow | Output | Denoising | Wall | Peak workspace | Sampled VRAM |
|---|---|---:|---:|---:|---:|
| Balanced conservatory portrait, seed 5101 | 768×1024 | 31.82 s | 41.92 s | 728 MiB | 777 MiB |
| Refined sweater edit, seed 2731 | 1024×1024 | 115.10 s | 125.92 s | 952 MiB | 1,001 MiB |
| Balanced café portrait + station, seed 6083 | 1024×1024 | 99.67 s | 108.39 s | 986.8 MiB | 1,035 MiB |
| x2plus on the 1024 café portrait | 2048×2048 | — | 29.43 s | 602.7 MiB | 651 MiB |

All three generations kept all four single-block chains and all 20
double blocks on CUDA. WSL recorded no swap I/O. GPU sampling used a
200 ms interval, with gaps up to 240 ms and temperatures up to 73 °C.
The edits used different prompts and schedules, so their times cannot
isolate the cost of adding a second reference.

The rectangular target progressed from 384×512 to 576×768 to 768×1024.
The face, curls and jacket looked natural. The sweater turned burgundy
as requested. The glasses, smile and framing remained recognizable,
though the skin looked warmer and the background patron changed.
The combined edit retained the arch, green shutters and readable
VERONA sign. The man kept his glasses and smile but gained a shirt
collar and appeared under much stronger sunlight.
The 2048 upscale preserved the framing and ran in one input tile, so
this does not test seams between tiles.

**Reference resizing.** Both edit paths call `fit_refs_for_attention`
in [iris.c](../iris.c) before encoding. The check estimates the memory
for a dense FP32 attention matrix across 24 heads, reserves 512 text
positions and applies a 4 GiB limit inherited from Metal. This also
affects hybrid CUDA even though its attention is tiled. The single
1024 reference was encoded at 720×720. The two 1024 references were
each encoded at 512×512. With the actual 128 text rows the final calls
therefore used 6,249 and 6,272 tokens respectively. Neither run tested
full-resolution references or crossed the 9,728-token tuning threshold.

Logs, commands, telemetry and outputs are in
`~/iris-lite-laptop/hires-check.CWPsxI` on WSL.

### Full-size CUDA reference trial

On 2026-12-26 a scratch hybrid build repeated the [sweater edit](#rectangular-generation-and-high-resolution-edits)
on the MX330. The saved control and new run used the same 1024 café PNG,
prompt, seed 2731, Quality checkpoint, four Refined steps, TAEF2 for both
directions and four OpenBLAS threads. Both included fresh text encoding
with a warm transformer file. Only the reference resolution changed.

The trial allowed the unscaled input for compact Quality when the
adaptive CUDA workspace, tiled long attention, joint attention and
single-block chain were available. It capped the estimate at 9,728
tokens and checked available workspace at 160 KiB per token, a rounded
estimate for the chunked INT8 path. Reserving 512 text rows gave
8,704 tokens and a 1,360 MiB budget check. Actual conditioning used
128 rows. The target still grew from 512 to 1024 while the reference
kept its encoded size throughout.

| Metric | Standard, 720 reference | Trial, 1024 reference |
|---|---:|---:|
| Combined tokens, first two / last two steps | 3,177 / 6,249 | 5,248 / 8,320 |
| TAEF2 reference encoding | 0.7 s | 1.4 s |
| Denoising | 115.10 s | 194.44 s |
| Wall time | 125.92 s | 206.16 s |
| Peak RSS | 4.36 GiB | 4.45 GiB |
| CUDA workspace | 952.0 MiB | 1,267.5 MiB |
| Sampled peak VRAM | 1,001 MiB | 1,315 MiB |

Both runs used CUDA for all 100 attention calls, 20 double blocks
and four single-block chains. Both encoded text in 7.2 s, stayed on
AC with no WSL swap I/O and had a median active GPU clock of 1,708 MHz.
The extra reference tokens were present at every denoising step.
The first two steps alone grew from 30.08 to 64.22 s.

Both edits turned the sweater burgundy. Relative to the source, the
full reference held the glasses and smile more closely but increased
warmth and contrast. Mean absolute RGB error on a 0–255 scale fell
from 18.77 to 14.14 around the glasses and 20.42 to 15.47 around
the smile. It rose from 6.25 to 6.43 on the window and 9.19 to
10.72 on the background patron. Cosine similarity of the source and
edited luma gradients rose from 0.38 to 0.95 around the glasses and
0.56 to 0.90 around the smile. These fixed-crop checks measure local
alignment and color changes. They cannot establish general identity
preservation from one seed.

The scratch sizing check retained the existing resize when the tuned
path was disabled, the workspace cap was fixed at 640 MiB, or two
1024 references exceeded the trial budget. No two-reference image
was generated in this trial. Keep the existing default given the 64%
increase in wall time. Scripts, metrics, logs and PNG are in
`~/iris-lite-laptop/ref-budget.4eRo6d`.

### Station lettering at step two

On 2026-12-26 the same scratch build edited a 1024 station image with
Quality, TAEF2, seed 6083 and 128 text rows. Both runs requested 1024
with `--progressive preview` and saved the 512 prediction after step two.
The prompt was “Change only the green wooden shutters to deep red. Keep
the station facade, lettering, clock, textures, lighting and framing
unchanged.” The sign text was absent from the prompt.

| Reference | Text encoding | Denoising start to preview decode start | Wall time | Sampled peak VRAM |
|---|---:|---:|---:|---:|
| Standard 720 | 7.0 s | 30.52 s | 39.38 s | 771 MiB |
| Trial 1024 | 3.6 s | 64.78 s | 71.66 s | 847 MiB |

Both runs kept all 50 attention calls, 10 double blocks and two
single-block chains on CUDA with no WSL swap activity. The trial
initialized CUDA during the budget check, before the text timer.
Compare the denoising intervals separately from startup.

Both previews turned the shutters red and kept VERONA readable. Neither
clearly preserved the clock numerals better. Against the source reduced
to 512 with Lanczos, mean absolute RGB error rose from 31.28 to 37.22
on the sign and 36.43 to 46.15 on the clock (0–255 scale). Small shifts
affect these fixed crops. The preview gives no clear reason to spend
twice as long denoising for lettering. The last two steps were skipped,
so final 1024 detail remains untested on this example. See `lettering.sh`
and `lettering_metrics.py` in the same trial directory.

**Finished 1024 edit.** On 2026-12-26 we completed all four Refined steps
(`512 → 512 → 1024 → 1024`) on the same `station-22.png`, prompt and seed
(`6083`) using the same trial binary (`TRIAL_ORIGINAL=1` for 720 vs.
full 1024, where TAEF2 encoded the 1024 reference in strips):

| Reference | Denoising | Wall time | Peak RSS | CUDA workspace | Sampled VRAM | VERONA / clock MAE vs. source |
|---|---:|---:|---:|---:|---:|---:|
| Standard 720 | 110.42 s | 117.56 s | 4.36 GiB | 952.0 MiB | 1,001 MiB | 12.42 / 23.99 |
| Trial 1024 | 193.89 s | 202.73 s | 4.45 GiB | 1,267.5 MiB | 1,315 MiB | 5.81 / 14.89 |

Both finished outputs kept `VERONA` crisp and all clock Roman numerals
readable; the 1024 reference held fine clock tick marks and sign alignment
closer, at +85.17 s (+72%) wall time and +314 MiB sampled VRAM. Keep the
existing reference resizing limit rather than adding an opt-in full-reference
mode.

### Rectangular 1024×768 preset comparison

On 2026-12-26 we compared all four high-resolution paths on a rectangular
1024×768 café scene with face, hands and chalkboard lettering (`FRESH ROAST
DAILY`, seed `7201`, shared saved 128-row Quality embedding, TAEF2, four
OpenBLAS threads, AC power, zero swap):

| Path | Steps / schedule | Denoising | Wall | Peak RSS | CUDA workspace | Sampled VRAM | Visual summary |
|---|---|---:|---:|---:|---:|---:|---|
| 512×384 + `--upscale quality` | 4 + x2plus | 24.69 s | 32.49 s | 4.13 GiB | 262.3 MiB | 311 MiB | Lowest VRAM; inherited half-res headless framing and misspelled `DALY`. |
| `--progressive balanced` | 4 (`512→512→768→1024`) | 35.67 s | 38.23 s | 4.25 GiB | 728.0 MiB | 777 MiB | Sharper hands and pitcher; lettering still garbled (`ROASᵀ` / `DIALY`). |
| `--progressive refined` | 4 (`512→512→1024→1024`) | 51.22 s | 54.99 s | 4.22 GiB | 728.0 MiB | 777 MiB | Two full-res passes fixed spelling cleanly (`FRESH ROAST DAILY`), saving 20 s vs. native; kept half-res framing. |
| Native 1024×768 | 4 | 71.57 s | 74.93 s | 4.22 GiB | 728.0 MiB | 777 MiB | Only path with full-res global composition (included roaster's face and chalkboard behind him). |

Logs, zoomed station crops (`station-crops.png`) and PNGs are in
`~/iris-lite-laptop/hires-finish.lDqB9Z` on WSL.

## Final image upscaling on the MX330

On 2026-12-24, a standalone experiment enlarged finished RGB images
after the generator exited. This allows a user to select one result
and pay for upscaling only once. The experiment leaves the sampler and
latent resolution unchanged.

| Input → output (square side) | CPU Lanczos | General x4v3 wall | Sampled VRAM | x2plus wall | Sampled VRAM |
|---|---:|---:|---:|---:|---:|
| 512 → 1024 café portrait | 36.5 ms | 3.89 s | 195 MiB | 12.77 s | 655 MiB |
| 512 → 1024 Amalfi poster | 24.2 ms | 4.29 s | 195 MiB | 12.83 s | 655 MiB |
| 768 → 1536 café portrait | 74.7 ms | 7.23 s | 359 MiB | 28.30 s | 1299 MiB |

For the portrait, generating at 512 then running x2plus took **36.35 s**
in total with saved text. Generating at 768 then running x2plus took
**75.11 s** for a 1536 image. The two processes ran sequentially, so
their memory peaks do not add. The larger x2plus run used about twice
the default Iris workspace budget. Test overlapping image tiles before
targeting smaller GPUs or larger inputs.

The [official Real-ESRGAN checkpoints](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md)
ran in a scratch CUDA program using Iris's FP32 convolution and cuBLAS.
It loaded preconverted weights, kept full-frame activations and tiled
the convolution work. `RealESRGAN_x2plus` used the EMA weights and
produced 2× directly. `realesr-general-x4v3` used the standard weights
without denoising interpolation and produced 4×, followed by Iris
Lanczos downsampling to 2×. Neither used face enhancement. Compared
with an independent CPU calculation on a 16×16 input, maximum absolute
errors before clipping were below 0.000003 for both models.

Each learned time covers one new process including CUDA startup, weight
loading, PNG I/O and any final resize. VRAM was sampled every 80 ms.
On the 512 portrait the networks alone took 2.76 s for General and
12.23 s for x2plus. CPU Lanczos times cover only `iris_image_resize`
(median of ten calls after one warm-up, excluding I/O).

**Fidelity check.** Reduce the native 1024 portrait from the 1 GiB run
to 512 with Lanczos, enlarge it, then compare against that same original.

| Method | Mean absolute RGB error (0–255) | PSNR |
|---|---:|---:|
| Lanczos | 1.79 | 34.62 dB |
| General x4v3 | 3.41 | 31.45 dB |
| x2plus | 3.57 | 31.35 dB |

Lanczos stayed closest to the original pixels on this control.
On the generated 512 portrait, x2plus gave the skin, beard and knitwear
more natural texture than General, which smoothed the forehead and
emphasized edges. General sharpened the poster lettering well. Both
learned methods removed some paper grain and can invent detail.
These two subjects support trying x2plus as an optional final pass
alongside Lanczos. They do not establish a universal quality ranking.

The local WSL directory `~/iris-lite-laptop/scale.P2gAe4` holds
the scratch programs, weights, logs and images for both experiments.
The [integrated command](#integrated-2x-upscaling) below uses x2plus with color preservation.

### Face restoration with GFPGAN

On 2026-12-24, a separate CPU test applied [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN)
to the central face in each source image. It followed the [reference
pipeline](https://github.com/TencentARC/GFPGAN/blob/master/gfpgan/utils.py)
with RetinaFace ResNet50 detection, a 512×512 aligned crop and a ParseNet
mask. Each restored face was blended onto the existing CUDA x2plus result.
The three checkpoints total 543 MB. The WSL scratch environment used
PyTorch 2.7.1 CPU, four inference threads, two OpenCV threads and a
fixed PyTorch seed of 0 per input.

| Input | Extra CPU time | Lanczos highlights | x2plus highlights | x2plus + GFPGAN highlights |
|---|---:|---:|---:|---:|
| Café 512 | 6.39 s | 1.94% | 2.83% | 1.40% |
| Café 768 | 6.83 s | 4.19% | 5.87% | 2.47% |
| Raincoat 512 | 6.30 s | 0% | 0% | 0% |
| Café 1024 reduced to 512 | 6.22 s | 2.81% | 4.42% | 1.25% |

These are individual measurements after model loading, including reading
both PNGs, detection, restoration, blending and saving. The four-image
process took 29.97 s including startup and peaked at 1.67 GiB RSS.
Restoration itself took 2.63–2.82 s per face and parsing and blending
took another 3.03–3.09 s per image. CUDA face restoration remains untested.

Highlights are the share of pixels with luma ≥240 using Rec. 709
coefficients on 8-bit RGB within a fixed face ellipse for each scene.
On the 768 portrait, mean luma increased by only 0.90 with x2plus
relative to Lanczos, but the red channel reached 255 on 4.74% of pixels,
up from 0.48%. GFPGAN reduced that share to 0.15%.

The small raincoat face gained clearer eyes and teeth but the smile
changed. On the café portraits the restored faces lost fine lines and
detail near the glasses. Against the known 1024 original, mean absolute
RGB error in the face region rose from 5.92 with Lanczos to 8.44 with
x2plus and 11.33 with GFPGAN. This favors selective use on small or
damaged faces. Keep it experimental and test highlight preservation
directly for close-ups. The local test harness and per-stage timings are
in `~/iris-lite-laptop/scale.P2gAe4/faces`.

### Lanczos color with x2plus detail

On 2026-12-24, a standalone C test combined the existing 2× Lanczos
and x2plus outputs for five inputs. It kept the Lanczos lighting while
bringing out the glasses, beard and sweater texture from x2plus. Both
upscales still have to run. No face detector or restoration model is needed.

For each pixel, compute the difference in luma between x2plus and
Lanczos (Rec. 709 coefficients on 8-bit RGB). Subtract a Gaussian blur
of that difference and add the remainder equally to all three Lanczos
channels. The fine setting uses σ = 1 output pixel. The wide setting
uses σ = 2.5 pixels, transferring more texture. Both use a separable
filter with radius `ceil(3σ)` and replicated borders.

For highlight and shadow protection, let `h` be the smallest distance
of any Lanczos channel to the boundary in the adjustment direction
(255 for positive, 0 for negative). Above half that distance, reduce the
adjustment magnitude `v` to `h - h²/(4v)`. Cap the magnitude at
`max(0, h - 1)` before rounding. Across all five inputs this preserved
the exact RGB channel differences of Lanczos and never drove a new
channel to 0 or 255. An unprotected fine variant clipped channels
independently and lost that guarantee.

| Café 768 → 1536, same face region | Mean luma | Luma ≥240 | Red at 255 | Edge difference from x2plus |
|---|---:|---:|---:|---:|
| Lanczos | 150.49 | 4.19% | 0.48% | 16.49 |
| x2plus | 151.39 | 5.87% | 4.74% | 0 |
| Fine, unprotected | 150.49 | 4.06% | 0.28% | 3.78 |
| Fine, protected | 150.50 | 4.05% | 0.14% | 3.88 |
| Wide, protected | 150.49 | 4.04% | 0.11% | 1.88 |

Edge difference is the RMS difference of four-neighbor luma Laplacians.
It measures similarity to x2plus, including any artifacts. The wide
setting matched x2plus edges more closely on all five inputs. The fine
setting kept more of the original texture. On the known 1024 portrait
reduced to 512 and enlarged again, mean absolute RGB error over the
face was 5.92 for Lanczos, 6.89 for fine, 7.65 for wide and 8.44 for
x2plus. This one control favors fine for fidelity. Inspect the Amalfi
poster too, where the wide setting smooths some of the paper grain.

Combining the images on one CPU thread took 19–27 ms for 1024 output
and 48 ms for 1536 with the wide setting (median of seven calls after
one warm-up per input, excluding both upscalers and file I/O). Three
temporary float planes took 12 and 27 MiB respectively. The local
WSL directory `~/iris-lite-laptop/scale.P2gAe4/detail` holds the
prototype, checks, measurements and comparison viewer source.

### Integrated 2x upscaling

On 2026-12-24 the hybrid CUDA build enlarged the saved café portraits
with `./iris --upscale quality -i input.png -o output.png`. Quality uses
the wide, protected blend above. Fast uses Lanczos alone and reproduced
the earlier 512 → 1024 Lanczos PNG byte for byte.

| Square sides | Workspace limit | Peak workspace | Sampled VRAM | Wall | Mean / max RGB difference |
|---|---:|---:|---:|---:|---:|
| 512 → 1024 | 640 MiB | 218.7 MiB | 267 MiB | 13.57 s | 0.000036 / 1 |
| 768 → 1536 | 640 MiB | 378.7 MiB | 427 MiB | 29.12 s | 0.000038 / 1 |
| 512 → 1024 | 192 MiB | 162.7 MiB | 211 MiB | 39.79 s | 0.065505 / 11 |

Each row covers one fresh process including CUDA startup, model loading,
both upscales, color preservation and PNG I/O. VRAM was sampled every
80 ms. Differences use the earlier full-frame x2plus and wide blend as
the reference on a 0–255 scale. Timings are spot checks.

An initial 512-pixel tile with 32 pixels of context produced visible
numerical discontinuities at internal edges on the 768 portrait (maximum
RGB difference 45). The integrated path keeps the residual blocks
together for inputs up to 1024×1024 at the default budget. It runs the
last expansion and three convolutions in strips with four extra rows
per internal edge. A rolling buffer holds the blur rows for the blend.
The earlier full-frame x2plus experiment peaked at 1299 MiB on the
768 input. Strips brought that down to 427 MiB including the blend.

Larger inputs and tighter budgets can still require overlapping input
tiles. The 192 MiB run used 384-pixel tiles with 96 pixels of context
at internal edges. Expect additional work and possible small differences
near joins. CPU inference uses 256-pixel tiles.

In a two-step 96×64 Quality run, the enlarged final PNG and both types
of enlarged intermediate previews matched separate upscales of the
native PNGs byte for byte. The interactive load, Fast upscale and save
sequence also preserved the seed and matched the standalone command.

### Packing 3x3 neighborhoods on CUDA

On 2026-12-25 the MX330 repeated the standalone Quality upscales with
the same saved café portraits, x2plus weights, color preservation and
four OpenBLAS threads. The control was the hybrid build at `e30a7d1`.
The 23 residual blocks already kept their activations on the GPU.
Preparing the input matrix for each 3×3 convolution (`im2col`) accounted
for about 65% of the original CUDA time on both portraits.

The original kernel used a separate thread for each of the nine taps
and repeated the channel and pixel calculations. One thread now finds
the center pixel once per input channel and writes all nine neighbors,
including zeros at padded edges. Adjacent threads write consecutive
pixels. This preserves the FP32 matrix layout, cuBLAS multiplication,
activation functions, tile sizes and strip boundaries. The same kernel
serves TAEF2 and the original VAE on the hybrid backend.

**End-to-end check.** Two fresh processes per build and size ran
`./iris -v --upscale quality -i input.png -o output.png` on AC.
Wall time includes loading the model, CUDA startup, the color blend
and PNG I/O. Both builds used the default workspace policy.

| Square sides | Control runs | Integrated runs | Mean time saved | Peak workspace | Sampled VRAM |
|---|---:|---:|---:|---:|---:|
| 512 → 1024 | 13.67, 13.13 s | 7.70, 7.78 s | 5.66 s (42%) | 218.7 MiB | 267 MiB |
| 768 → 1536 | 28.91, 28.63 s | 17.05, 16.56 s | 11.97 s (42%) | 378.7 MiB | 427 MiB |

All eight PNGs matched the [earlier integrated outputs](#integrated-2x-upscaling)
byte for byte. Peak workspace and sampled VRAM were unchanged. At peak
memory use the median GPU clock for each run was 1,708–1,733 MHz.
VRAM sampling used an 80 ms interval. WSL recorded no swap I/O.

**Profile.** A scratch build recorded CUDA events on the inference
stream, collecting intervals in batches of 1,024. The table shows
seconds per upscale in one instrumented run per configuration.

| CUDA work | 512 before | 512 after | 768 before | 768 after |
|---|---:|---:|---:|---:|
| Pack 3×3 neighborhoods | 8.100 | 2.708 | 18.232 | 6.165 |
| FP32 matrix multiplication | 3.951 | 3.953 | 8.855 | 8.851 |
| Bias and activation | 0.175 | 0.174 | 0.387 | 0.387 |
| Residual additions | 0.095 | 0.095 | 0.214 | 0.214 |
| Device copies and nearest-neighbor expansion | 0.033 | 0.033 | 0.073 | 0.074 |
| Uploads and readback | 0.033 | 0.032 | 0.046 | 0.048 |
| **Total** | **12.387** | **6.995** | **27.807** | **15.739** |

Grouping those intervals by layer, the residual blocks took
11.32 → 6.34 s at 512 and 25.49 → 14.30 s at 768. The final strips
took 0.92 → 0.55 s and 2.02 → 1.23 s respectively. CPU wall timers
in the control measured 43/88 ms for Lanczos, 33/67 ms for color
preservation and 41/97 ms for PNG input and output at 512/768.
CUDA initialization, loading weights and CPU work are outside the GPU
totals. Matrix multiplication is now the largest component.

**Tile sweep.** With the new kernel, 1,024, 2,048, 4,096 and 8,192
output pixels per matrix multiplication took 8.29, 7.81, 8.08 and
7.98 s at 512 in single runs. At 768, 2,048 saved 13.5 MiB but took
17.25 s versus 16.50 s at 4,096. There was no consistent speed gain
from changing the existing 4,096-pixel setting.

**Shared paths.** The same build also ran the CUDA encoder and decoder
directly on deterministic FP32 inputs with installed TAEF2 weights.
Each row shows the median of three calls after a warm-up, including
the uploads and readback. The last row uses synthetic FP32 weights to
exercise one convolution through the original VAE offload entry point.

| Isolated operation | Before | After |
|---|---:|---:|
| TAEF2 encode, 512×512 | 503 ms | 318 ms |
| TAEF2 decode, 512×512 | 618 ms | 379 ms |
| TAEF2 decode, 1024×1024 | 2,588 ms | 1,598 ms |
| Original VAE convolution, 64 → 64 channels at 256×256 | 30.7 ms | 23.4 ms |

All four FP32 output buffers matched byte for byte. These are component
times. The transformer does not use this kernel. The weight-free
`make test-cuda-conv` checks all nine taps across channels, padding,
partial tiles and both strides. Logs, profiles and comparisons are in
`~/iris-lite-laptop/x2plus-profile.mx5Rph`.

### Checking x2plus tile joins

On 2026-12-26 the hybrid CUDA build upscaled a 768×768 crop of
`station-22.png` (origin 128, 88) to 1536×1536 with `--upscale quality`.
The default used one tile. Setting `IRIS_CUDA_OFFLOAD_MIB=320` selected
a 640 px limit and four 384 px cores with 128 px of context at each
internal edge. Both joins crossed the VERONA sign.

| Tiles | CUDA workspace | Sampled peak VRAM | Wall time |
|---|---:|---:|---:|
| One | 378.7 MiB | 427 MiB | 16.81 s |
| Four | 290.7 MiB | 339 MiB | 29.29 s |

Only 14,568 of 2,359,296 output pixels differed (0.62%). The largest
channel difference was 1 on a 0–255 scale. Mean absolute RGB error was
0.0062 overall, 0.0497 in the 32-row band centered on the horizontal
join and 0.0318 in the corresponding vertical band. No seam was visible.
Keep the current overlap. This checks one image and one workspace cap.
Timing is indicative only, with a 1.08 s gap in the tiled GPU samples.
See `~/iris-lite-laptop/quick-check.V3Fd5r/seams.py` and adjacent logs.
