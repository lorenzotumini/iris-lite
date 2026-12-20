# Quantization experiments (INT8, GGUF, and 4-bit Q4_K)

This document covers weight quantization experiments on the MX330 laptop for FLUX.2 Klein 4B, comparing Iris Lite INT8 sidecars, `stable-diffusion.cpp` GGUF models, and 4-bit (`Q4_K`) kernels.

- [Iris Lite Quality v1](#iris-lite-quality-v1)
- [Iris Lite Fast v1](#iris-lite-fast-v1)
- [Iris Lite Small size estimates](#iris-lite-small-size-estimates)
- [Small trial with Q4_K single-block inputs](#small-trial-with-q4_k-single-block-inputs)
- [INT8 single-block projections](#int8-single-block-projections)
- [INT8 double-block MLP projections (`--double-mlp`)](#int8-double-block-mlp-projections)
- [Compact INT8 checkpoint](#compact-int8-checkpoint)
- [INT8 double-block attention weights](#int8-double-block-attention-weights)
- [Calibrated Q5_K and Q6_K MLP weights](#calibrated-q5_k-and-q6_k-mlp-weights)
- [Shared CUDA workspace for mixed MLP projections](#shared-cuda-workspace-for-mixed-mlp-projections)
- [Fused INT8 single blocks with Q5_K double blocks and Q6_K Qwen3](#fused-int8-single-blocks-with-q5_k-double-blocks-and-q6_k-qwen3)
- [INT8 Qwen3 weights and activation precision](encoder-and-vae.md#int8-qwen3-weights)
- [Four-step FLUX.2 GGUF comparison (`stable-diffusion.cpp`)](#four-step-flux2-gguf-comparison)
- [Fixed-precision VRAM controls (residency vs. lower-bit weights)](#fixed-precision-vram-controls)
- [Full-size 4-bit MLP projection microbenchmark](#full-size-4-bit-mlp-projection-microbenchmark)
- [Q4_K placement in within-block resident single blocks](#q4_k-placement-in-within-block-resident-single-blocks)
- [Historical intermediate recipes and legacy sidecars](#historical-intermediate-recipes-and-legacy-sidecars)

---

## Iris Lite Quality v1

The [standalone release recipe](models.md#iris-lite-quality-v1) freezes the 6.87 GiB compact
INT8 model. The [6.48 GiB mixed trial](#fused-int8-single-blocks-with-q5_k-double-blocks-and-q6_k-qwen3)
showed no clear wall-time advantage and altered the violin geometry on
one seed. Quality v1 keeps the fused INT8 single-block inputs and the
INT8 double-block MLP, attention and Qwen3 projections. The original
VAE and tokenizer are included.

The release packer verified the upstream files and built an 18-file
directory from the BF16 source. The two packed Safetensors files include
modification notices. Their tensor descriptors and payload bytes matched
the compact INT8 prototype exactly, including all 190 encoder and 100
transformer quantized matrices and their scales. The three FLUX.2
`make test` PNGs also matched byte for byte with engine `5ea4f20`.
Tests covered 64×64 and 512×512 generation and the 256×256 reference edit.

A fresh-prompt comparison used seed 318, four steps and 384×384 with
each model's own text encoder. The prompt was “A red enamel kettle with
a curved black handle and a short silver spout beside a blue ceramic mug
on a wooden kitchen table, morning light through a window, editorial
photograph”. Both the original BF16 and Quality images showed a kettle
with two spouts. The composition remained similar, with small differences
in shape and lighting. This single example illustrates a shared limitation.
The comparison and packaging logs are in `~/iris-lite-laptop/quality-check.WUEx3l`.

## Iris Lite Fast v1

The [Fast packer](models.md#iris-lite-fast-v1) rebuilt the pinned EPFL VITA one-step
transformer with the same 100 INT8 projection choices as Quality. The
4,074,429,521-byte file matched the [RDM prototype](mx330-baseline-and-setup.md#one-step-klein-on-the-mx330)
by SHA-256. Hard-linking the Qwen3, tokenizer and VAE files shared
3,302,225,660 bytes. Installing from the compact transformer with
`--copy` produced an independent directory with identical checksums.

On the MX330 the stock hybrid CLI produced the same seed 831 raincoat
PNG as the scratch build with a fresh prompt and with a saved embedding.
Quality's four-step saved-embedding PNG was also unchanged. At 512×512
with TAEF2 and four OpenBLAS threads, the saved-embedding comparison
took 8.30 s for Fast and 8.09 s for the prototype. Both peaked at
4.12 GiB process RSS and 345 MiB sampled VRAM. All five double blocks
and the 20-block single chain kept their intermediate states on CUDA.
Fresh Fast runs varied with load. One took 17.26 s during a CPU build,
another took 24.09 s with GPU utilization above 50% in only 24% of samples,
and a repeat took 13.74 s. Treat these as individual checks.

`make test` passed both FLUX.2 generations and the reference edit
with the original VAE. [Fast profile checks](../debug/test_fast.py)
covered sharing, defaults, exact-fit and truncated chat inputs, saved
embeddings and a generation. Interactive mode reused a cached prompt
and the fresh interactive TAEF2 pixels matched the normal CLI.
Logs are in `~/iris-lite-laptop/flux2-rdm.kohqVJ/integrate`.

---

## Iris Lite Small size estimates

These are projected directory sizes from the Quality v1 tensor shapes.
Each row adds one change to the preceding row. The estimates replace
one INT8 byte per weight plus four bytes per row with 144 bytes per
256 weights for Q4_K or 176 for Q5_K. Every selected row is divisible
by 256. Header changes and packing alignment are excluded.

| Cumulative change | Estimated size | Additional saving |
|---|---:|---:|
| Quality v1 | 6.87 GiB | — |
| Q4_K on 20 fused single-block inputs (QKV, gate and up) | 6.18 GiB | 711 MiB |
| Q4_K on 20 single-block outputs | 5.87 GiB | 315 MiB |
| Q4_K on 20 double-block MLP matrices | 5.52 GiB | 355 MiB |
| Q5_K on 81 Qwen3 MLP matrices | 4.93 GiB | 603 MiB |

Keeping Qwen3 unchanged through the 5.52 GiB candidate lets preview
and final runs share the same saved embeddings. For each candidate,
compare two-step previews with both two-step and four-step Quality
images using the same prompt and seed. The [earlier Q4_K input
trial](#q4_k-placement-in-within-block-resident-single-blocks) predates
chaining and the tuned INT8 kernels.

## Small trial with Q4_K single-block inputs

The scratch build based on `6156c63` replaced the 20 fused QKV, gate
and up matrices with Q4_K packed directly from the BF16 source. Each
matrix stayed fused in one ggml CUDA matrix multiply with Q8_1
activations. The adapter reused the Iris Lite workspace and ran SwiGLU
on the GPU. Output projections, double blocks, Qwen3 and the VAE kept
the Quality v1 recipe. This experiment requires the scratch loader.

The transformer file shrank from 4,074,429,673 to 3,329,036,937 bytes
(711 MiB saved). Model sizes below count the unchanged components once.
The test directory links to those components in Quality.

| Model | Model size | Peak process RSS | Sampled VRAM during denoising | Sampled peak VRAM overall |
|---|---:|---:|---:|---:|
| Quality v1 | 6.87 GiB | 4.48 GiB | 439 MiB | 599 MiB |
| Q4_K fused inputs | 6.18 GiB | 3.79 GiB | 405 MiB | 599 MiB |

Each row held at both two and four steps on the MX330 with the same
saved Quality bookshop embedding, seed 56, 512×512 and four OpenBLAS
threads. These runs exclude text encoding. All 20 single blocks stayed
chained on the GPU at every step. The four-step Quality PNG matched
the archived reference byte for byte.

Both previews kept the storefront framing, wet pavement and legible
green `OPEN` sign. The door and reflections differed. Against four-step
Quality, mean absolute RGB differences on a 0–255 scale were 29.24
for two-step Quality and 30.62 for two-step Q4_K. After box averaging
to 32×32 they were 21.48 and 22.36. At equal step counts the difference
between recipes was 11.08 at two steps and 11.38 at four. On this seed
the step count changed the image more than the weight format did.

**Speed remains open.** The laptop was in concurrent use. The 200 ms
GPU sampling logs had gaps of about 3.1 s in three of four generations
and in a separate replay. Even with identical inputs, warmed Quality
chains took 4.75–7.29 s. Repeated outputs within each recipe were
byte-identical. Repeat the paired chain replay on an idle laptop before
ranking speeds. Archive with raw timings, images and scratch scripts:
`~/iris-lite-laptop/flux2-small-input.t6Jzo8`.

---

## INT8 single-block projections

`iris-quantize` prequantizes each weight row to INT8 with a separate FP32 scale, tying the sidecar to the source safetensors identity. During inference, CUDA uploads the INT8 weights and scales, quantizes activations per row on-device, runs `cublasGemmEx` with INT32 accumulation, and rescales to FP32.

### Standalone single-block projection benchmark (1,536 rows, 1 warmup + 7 calls)

| Projection | BF16 upload + FP32 GEMM | INT8 full projection | FP32 / INT8 explicit workspace |
|---|---:|---:|---:|
| Fused QKV + MLP (`3072 → 27648`) | 513.7 ms | 262.9 ms | 536.0 / 265.6 MiB |
| Output (`12288 → 3072`) | 240.4 ms | 128.2 ms | 266.0 / 144.0 MiB |

Relative L2 error vs. FP32 was 1.11%–2.18% across the 5 fused components and 3.23% for the output projection. Packing all 40 single-block matrices took 24 s on the laptop (`iris-quantize`), occupying **2.29 GiB** (2,342.4 MiB in pilot).

### Full 512×512 comparison (4 steps, 4 OpenBLAS threads, pre-resident single blocks)

| Prompt and seed | FP32 wall | INT8 wall | FP32 / INT8 denoise | Mean abs RGB diff |
|---|---:|---:|---:|---:|
| Apple, 123 | 135.43 s | 108.31 s | 104.93 / 83.06 s | 6.09 / 255 |
| Violin maker, 914 | 142.26 s | 105.86 s | 105.74 / 74.77 s | 6.79 / 255 |
| Rainy city, 56 | 145.53 s | 108.79 s | 113.94 / 74.15 s | 8.64 / 255 |

Single-block INT8 (160 INT8 projections + 419 FP32 CUDA projections) cut average wall time by **24%** at the same **599 MiB** sampled peak VRAM (550.3 MiB explicit workspace).

---

## INT8 double-block MLP projections

`iris-quantize --double-mlp` additionally packs the 20 image and text double-block MLP weights (60 matrices total, **3.11 GiB** on disk, packed in 28 s on the laptop). Attention projections remain BF16/FP32.

512×512 comparison (4 steps, 4 OpenBLAS threads, pre-resident blocks):

| Prompt and seed | Single-block INT8 | Expanded INT8 | Double-block time, single / expanded | Mean abs RGB diff |
|---|---:|---:|---:|---:|
| Apple, 123 | 104.36 s | 92.97 s | 23.34 / 18.89 s | 6.99 / 255 |
| Violin maker, 914 | 100.38 s | 92.13 s | 24.54 / 15.22 s | 12.07 / 255 |

Expanded INT8 (280 INT8 projections per image) cut average wall time by **9.6%**, double-block time by **28.8%**, and peak host RSS from 8.83–9.02 GiB down to **8.22–8.23 GiB**, at the same **599 MiB** sampled VRAM peak.

---

## Compact INT8 checkpoint

`iris-quantize --compact` writes a standalone transformer with the same
per-row signed INT8 weights and FP32 scales as the expanded sidecar. The
60 packed matrices cover the single-block input and output projections
and the double-block MLPs. Other tensors are copied from the original
checkpoint. The transformer lives in the usual model directory with its
config, Qwen3 encoder, tokenizer, and VAE.

Iris Lite detects the compact format when it opens the transformer and
validates the dimensions of its INT8 matrices and scales. The CUDA path
uses the existing INT8 projection kernels and resident schedules. CPU
fallback expands at most 256 output rows into a reusable FP32 workspace.
That workspace is 12 MiB for Klein 4B. The transformer stays memory mapped
when loaded through the eager-loading entry point as well.

| Transformer files for Klein 4B | Size |
|---|---:|
| Original BF16 | 7.22 GiB |
| Original BF16 plus expanded INT8 sidecar | 10.30 GiB |
| Compact INT8 transformer | 4.15 GiB |

The complete compact model directory is 11.81 GiB with the original
Qwen3 encoder and VAE, or 10.12 GiB with the
[packed 27-layer encoder](encoder-and-vae.md#mapped-token-lookup-and-packed-flux2-encoder).
Quantizing the [Qwen3 weights](encoder-and-vae.md#int8-qwen3-weights) brings
the complete model to 7.22 GiB.
The following comparisons used the original encoder. The compact model reproduced the expanded
sidecar's 512×512 four-step bookshop PNG and 256×256 two-reference edit PNG
byte for byte. CUDA ran 280 INT8 projections and four resident single-block
chains in the bookshop comparison.

| 512×512 run | Wall | Denoise | Peak process RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|
| Expanded INT8 sidecar | 92.46 s | 38.85 s | 7.93 GiB | 599 MiB |
| Compact INT8 | 113.61 s | 47.70 s | 7.92 GiB | 599 MiB |

Both runs encoded the prompt from scratch. Windows CPU activity during
denoising had medians of 61.4% and 56.6%, and the share of busy GPU samples
was 81.3% and 66.5%, respectively. These runs verified output and memory
use. The timing comparison includes substantial host load variation.
CPU fallback completed a 64×64 image with saved embeddings and one step
at 5.64 GiB peak process RSS. A separate OpenBLAS build invoked with
`--no-mmap` produced the same PNG using the compact transformer's mapped
loader. The full `make test` suite passed for the compact and original
BF16 checkpoints, and all 229 stored tensors matched their source
payloads byte for byte.

The local model directory, commands, and logs are in
`~/iris-lite-laptop/flux2-compact-int8.bSlkpg`.

---

## INT8 double-block attention weights

`iris-quantize --compact-attention` packs Q, K, V and the attention
output projection in both streams of all five double blocks. These 40
matrices use signed INT8 weights with one FP32 scale per output row.
The original 60 compact matrices keep their existing quantization.
The Klein 4B transformer shrank by **359.5 MiB**, from 4.15 to 3.79 GiB.
With the same [INT8 Qwen3 encoder](encoder-and-vae.md#int8-qwen3-weights)
and VAE, the model directory went from **7.22 to 6.87 GiB**.

The loader checks each projection's shape, type and scale layout. The
resident CUDA path expands the new weights into the shared projection
workspace and computes in FP32. Separate CUDA projections and tiled
CPU fallback also use FP32 math. Existing `--compact` models keep BF16
attention weights. The sidecar recipe is unchanged.

### First-step replay on the MX330

The replay used the saved INT8 Qwen3 bookshop embedding, seed 56,
512×512 and the first timestep of the four-step schedule. Each process
restored the same input states before running all five double blocks
once for warmup and twice for measurement. Relative L2 compares the
concatenated image and text states after block five against the 7.22 GiB
model. Only the attention projections varied.

| Attention weights / activations | Warm runs | Median for five blocks | Relative L2 | Peak process RSS during replay |
|---|---:|---:|---:|---:|
| BF16 / FP32 | 6 | 2.600 s | Reference | 3.53 GiB |
| INT8 / FP32 | 6 | 2.586 s | 2.46% | 3.18 GiB |
| INT8 / dynamic INT8 (experiment) | 4 | 1.967 s | 4.39% | 3.18 GiB |

All three used 201.6 MiB of explicit CUDA workspace and peaked at
249 MiB sampled VRAM during replay. GPU clocks were 1721–1733 MHz
during timed passes. WSL swap counters stayed flat. One INT8 / FP32
pass took 4.70 s during a Windows CPU spike to 99%. The medians include
that pass and a repeat pair. The small timing difference with FP32
activations is within run variation. Dynamic INT8 was about 24% faster
than INT8 / FP32 in this replay, with greater deviation. Keep FP32
activations for the quality candidate. The replay alone cannot establish
end-to-end speed or image quality for dynamic INT8.

### Image checks with FP32 attention activations

All three `make test` cases passed. Mean absolute RGB differences use
the 0–255 scale. The last column compares with archived images from the
7.22 GiB model using the same seeds and prompts.

| Test | Peak process RSS | Difference vs test reference | Difference vs 7.22 GiB |
|---|---:|---:|---:|
| 64×64 cat, 2 steps | 5.54 GiB | 8.24 | 4.25 |
| 512×512 apple, 4 steps | 6.14 GiB | 6.00 | 1.69 |
| 256×256 reference edit, 4 steps | 5.96 GiB | 11.96 | 5.78 |

Both four-step cases ran all 20 double blocks and four single-block
sequences with GPU-resident intermediates. WSL swapped pages during
the image tests. The observed RSS peak depends on mapped page residency,
so the previous suite's 7.72 GiB peak is a poor basis for estimating RAM
savings. With joint CUDA attention disabled, the separate path produced
finite states within 0.90% relative L2 of the resident replay. CPU tests
checked two basis vectors and rejection of malformed scale dimensions
for all 40 matrices.

The local model, replay harness and test logs are in
`~/iris-lite-laptop/flux2-double-int8.GNQInF`.

---

## Calibrated Q5_K and Q6_K MLP weights

The first Iris Lite Quality candidate uses **Q5_K for the gate and up
weights in both streams of double blocks 0–4 and in single blocks 18–19**.
Single blocks 0–17 use **Q6_K** for gate and up. The rest of the 6.87 GiB
model stays unchanged, including the INT8 QKV rows in the fused single
inputs. This is a scratch experiment on `6743b1d`. The current packer
and engine still use INT8.

### Calibration and validation

For each of four steps, a CUDA probe sampled the normalized MLP inputs
of all 30 gate/up pairs. It took 32 rows per stream, including the first
16 text rows and 16 spread over the remaining text positions. The image
rows were evenly spaced. Single blocks contributed both streams. The
512×512 bookshop prompt (seed 56) supplied the mean squared activation of
each input channel as the importance weight for ggml's K quantizers.
Packing started from the original BF16 weights.

The held-out inputs came from the 512×512 violin maker (seed 914) and
the 256×256 cat edit (seed 456). The projection test sampled 2,304 of
9,216 paired output channels per MLP without replacement (NumPy seed 42).
All candidates used the same row-wise INT8 activation rounding as the
baseline, followed by FP32 multiplication of reconstructed values.
The reference used original BF16 weights and unrounded FP32 inputs. For
each MLP, prompt and step, the test divided squared SwiGLU output error
by squared reference norm, then averaged those ratios equally and took
the square root. This measures local sensitivity on the INT8 trajectory.
Later layers can amplify or suppress the differences in a real image.

| Gate / up weights | Estimated model size | Held-out relative error |
|---|---:|---:|
| Current INT8 / INT8 | 6.870 GiB | 5.47% |
| Q6_K / Q6_K | 6.584 GiB | 5.67% |
| Q6_K / Q5_K | 6.479 GiB | 6.13% |
| Q5_K / Q6_K | 6.479 GiB | 6.12% |
| Q5_K / Q5_K | 6.374 GiB | 6.55% |
| **12 Q5_K pairs and 18 Q6_K pairs** | **6.500 GiB** | **5.88%** |

The two uniform gate/up splits were nearly tied. Ranking pairs by the
increase in mean squared relative error on the bookshop example selected
the 12 Q5_K pairs above. At that same size, selecting the 24 individual
projections independently gave 5.88% held-out error as well. Keeping each
pair together allows a single matrix multiply. At the same 6.479 GiB
budget as the uniform splits, selecting 15 pairs gave 6.00%. See the
[per-MLP results](flux2-mlp-calibration.csv) for the zero-based indices,
format choices and errors in percent. Two formats in a column name are
in gate, up order.

On a ten-MLP subset (double blocks 0–1, both streams, and single blocks
0, 1, 5, 10, 15, 19), importance weighting reduced held-out error from
7.09% to 6.57% for Q5_K and from 5.91% to 5.75% for Q6_K.

### Full projection and image check

The 30 complete packed pairs occupied 1,303,216,128 bytes, saving
**379.27 MiB** over the INT8 weights and FP32 scales. Substituting those
payloads gives 6.4997 GiB before changes to container metadata. The
prototype reads separate files alongside the INT8 model.

One four-step cat edit ran all 120 gate/up calls through the ggml CUDA
backend from the local sd.cpp build (`da1c031`). That backend handles
activation quantization separately from the projection test. The other
projections stayed in Iris Lite. All 20 double blocks and four single
sequences retained their GPU-resident schedule. Mean absolute RGB
difference was 6.18/255 against the archived 6.87 GiB edit and 12.11/255
against the test reference (threshold 20). The original INT8 edit scored
11.96/255 against that reference.

The scratch run took 28.63 s to denoise and 55.01 s wall time, with
593 MiB sampled peak VRAM. Separate graph buffers and a single unpaired
run limit the performance conclusions. The [shared-workspace follow-up](#shared-cuda-workspace-for-mixed-mlp-projections)
compares both formats on a text-to-image prompt.

The local probes, scripts, packed pairs, image and logs are in
`~/iris-lite-laptop/flux2-mlp-calibration.d0Dk2n`.

---

## Shared CUDA workspace for mixed MLP projections

The MX330 scratch build on `5e321fa` ran the [calibrated recipe](#calibrated-q5_k-and-q6_k-mlp-weights)
using the ggml Q5_K and Q6_K matrix multiplication kernels directly
on Iris Lite's CUDA stream. Packed weights, quantized activations and
outputs used Iris Lite's workspace. The single blocks ran INT8 QKV
separately, with transposition, and combined those results with the
gate/up output in the SwiGLU kernel. The baseline retained its fused
INT8 input. Both paths kept all 20 double blocks and four single-block
sequences GPU-resident and used the transposed INT8 single-block output.

### Full generation

Four fresh processes rendered the bookshop prompt at 512×512, seed 56,
four steps and four OpenBLAS threads with the same instrumented executable.
Each run encoded the prompt with INT8 Qwen3 and decoded the image.

| Run order | Wall | Denoise | Double blocks | Single blocks | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| INT8 | 56.28 s | 31.26 s | 12.29 s | 18.21 s | 7.37 GiB | 599 MiB |
| Mixed | 68.82 s | 39.39 s | 12.66 s | 25.62 s | 5.96 GiB | 599 MiB |
| Mixed | 65.51 s | 37.04 s | 13.47 s | 22.58 s | 7.01 GiB | 599 MiB |
| INT8 | 64.05 s | 31.68 s | 9.88 s | 21.10 s | 7.37 GiB | 599 MiB |

Wall time averaged **60.17 s INT8 and 67.17 s mixed**. The size of
the gap is uncertain. Prompt encoding alone took 9.3–15.2 s, and the
first mixed run had early stalls. During denoising, Windows CPU usage
peaked at 86%, median GPU clocks by run were 1695–1708 MHz and maximum
temperature was 73 °C. WSL swapped pages during the tests. The mixed
prototype mapped separate packed weights alongside the INT8 checkpoint.
RSS here cannot establish the savings of a future standalone model.

Both runs of each format produced identical pixels. Between formats the
mean absolute RGB difference was 6.10/255 and the OPEN sign remained
legible. The 256×256 reference edit reproduced the earlier graph-based
mixed PNG byte for byte. Its sampled VRAM peak fell from 593 to 283 MiB.
The 512×512 whole-run peak remained unchanged.

### Projection replay

The first step was replayed with the saved embedding. For each of the
30 inputs, the probe ran INT8, mixed, mixed and INT8 on the same
normalized state. The final INT8 output fed the next layer. CUDA event
intervals include staging and synchronization. Medians are per call.

| Input projection | INT8 | Mixed |
|---|---:|---:|
| Double-block text gate/up | 57.04 ms | 57.31 ms |
| Double-block image gate/up | 89.90 ms | 91.36 ms |
| Single blocks 0–17, QKV and gate/up | 120.14 ms | 168.40 ms |
| Single blocks 18–19, QKV and gate/up | 117.62 ms | 163.82 ms |

All 20 single blocks were slower in the paired replay. In the first
18, median mixed times were 18.03 ms for weight upload, 108.34 ms
for activation quantization and Q6_K multiplication, and 41.78 ms for
INT8 QKV and packing. The gate/up work alone took about as long as
the entire fused INT8 projection. Scaling the group median differences
by call count suggests roughly **3.9 s** extra across four steps.

### Saved-embedding control

A final pair warmed the weight files, loaded the same bookshop embedding
and stopped before VAE decode. WSL swap counters were flat. Windows CPU
usage during denoising had a 22.5% median and 48% maximum for both runs.
Median GPU clocks were 1708 MHz mixed and 1695 MHz INT8.

| Order | Denoise | Double MLP inputs | Single inputs | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|
| Mixed | 34.74 s | 2.84 s | 13.53 s | 5.13 GiB | 385 MiB |
| INT8 | 31.45 s | 2.90 s | 9.68 s | 5.49 GiB | 439 MiB |

The input columns sum CUDA events across all four steps. The extra
**3.85 s** on single-block inputs agrees with the replay estimate.
Denoising overall took **3.29 s longer** in the mixed run. These figures
are more useful for estimating the cost of the recipe than the noisy
full-run wall difference. Denoising peaks of 385 and 439 MiB also held in
the four full runs. VAE decode set the overall 599 MiB peak in each.

Keep the single-block input fused in INT8 on the MX330 for now. The
double-block result supports testing Q5_K there independently. No
production kernel or model format change was made. Source probes,
build scripts, images and timing logs are in
`~/iris-lite-laptop/flux2-mlp-shared.RORNOt`.

---

## Fused INT8 single blocks with Q5_K double blocks and Q6_K Qwen3

The alternative recipe preserves the entire INT8 single-block input
matrix. Only the ten image and text gate/up pairs in the double blocks
use Q5_K. That saves **169.45 MiB** and puts the model at an estimated
**6.70 GiB**. Using [Q6_K for Qwen3 gate/up](encoder-and-vae.md#q6_k-gate-and-up-weights-in-qwen3)
saves another **232.45 MiB**, for **6.48 GiB** before metadata changes.
These are payload estimates. The scratch build maps the new weights
alongside the baseline checkpoint.

### Isolating double-block Q5_K

Two processes used the same saved INT8 bookshop embedding and stopped
before decode. Both retained four GPU-resident single-block chains,
80 transposed fused INT8 inputs, and 20 resident double blocks.

| Double MLP inputs | Denoise | Gate/up CUDA events | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|
| INT8 | 31.39 s | 2.92 s | 5.49 GiB | 439 MiB |
| Q5_K | 31.37 s | 2.87 s | 5.35 GiB | 439 MiB |

Median GPU clock was 1708 MHz in both runs. The 0.02 s difference is
within run variation. Final latent relative L2 difference was 19.97%.
This measures divergence over four steps and does not score image quality.

### Full generation checks

Fresh processes ran FLUX.2 Klein 4B on the MX330 with four OpenBLAS
threads, 512×512 and four denoising steps. Wall time includes model
loading, fresh prompt encoding, denoising, VAE decode and PNG export.

| Prompt and recipe, in run order | Encode | Denoise | Decode | Wall | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Violin maker 914, Q5_K + Q6_K FP32 | 8.0 s | 28.26 s | 14.2 s | 56.90 s | 7.99 GiB |
| Violin maker 914, INT8 | 11.9 s | 31.45 s | 11.2 s | 60.79 s | 7.37 GiB |
| Bookshop 56, INT8 | 9.1 s | 31.37 s | 12.0 s | 55.54 s | 7.37 GiB |
| Bookshop 56, Q5_K + Q6_K FP32 | 10.8 s | 28.17 s | 13.9 s | 58.71 s | 7.74 GiB |
| Violin maker 914, Q5_K only | 11.5 s | 31.49 s | 11.3 s | 56.71 s | 6.85 GiB |
| Violin maker 914, Q5_K + Q6_K direct | 13.8 s | 31.70 s | 11.6 s | 61.73 s | 8.24 GiB |
| Violin maker 914, Q6_K FP32 only | 11.0 s | 31.79 s | 13.8 s | 60.37 s | 8.40 GiB |

Q6_K FP32 expands the packed encoder matrices for FP32 computation.
The direct variant uses Q8_1 activations for those projections. All
seven runs peaked at **599 MiB sampled VRAM**. The prototype kept the
additional 1.03 GiB Q6_K mapping open after encoding. The encoder alone
used less RAM, but the complete prototype had higher peak RSS with
Q6_K.

The first two pairs averaged **57.81 s** with the combined FP32 recipe
and **58.17 s** with INT8. The faster recipe changed with the prompt.
WSL memory and GPU samples show recurring gaps of about three seconds
every 35 seconds. The gaps fell inside denoising on both INT8 runs
and outside denoising on both combined runs. The phase differences
therefore need caution. These are unadjusted times. Across the four
runs, median GPU clocks were 1695–1708 MHz, peak temperature was 73 °C,
Windows CPU samples reached 87% and WSL swap activity was light.
There is no clear wall-time win or guarantee of sub-minute generation.

The combined FP32 recipe kept the OPEN sign legible. Mean absolute RGB
differences from INT8 were 10.18/255 for the bookshop and 23.08/255
for the portrait. The instrument changed substantially. The baseline
showed a continuous neck and fingerboard while the combined FP32
version showed a detached scroll. The Q5_K-only portrait obscured
the neck, the Q6_K-only image showed a second narrow shaft, and the
direct variant gave a more coherent instrument. A single seed is
insufficient to rank these recipes for quality.

### Releasing the Q6_K mapping

A follow-up scratch build unmapped the Q6_K file after the final
encoder upload. The bookshop PNG matched the earlier combined FP32
run byte for byte. Peak RSS was **7.21 GiB** versus 7.74 GiB with
the mapping retained and 7.37 GiB for INT8. Sampled VRAM stayed at
599 MiB. This check took 68.35 s wall time (14.1 s encoding, 35.83 s
denoising, 12.8 s decoding). GPU sampling continued after the Windows
and WSL memory monitors stopped. The trace showed no three-second
sampling gaps in this run. One unpaired observation cannot establish
the timing impact of releasing the mapping.

Keep the INT8 baseline available. Check complex shapes and prompt
adherence on held-out examples before choosing a default. The local
scratch build, weights, images and logs are in
`~/iris-lite-laptop/flux2-quality-alt.m6Uxdk`. The shipped engine and
packer are unchanged.

---

## Four-step FLUX.2 GGUF comparison

Compared Iris Lite `eeb6a7e` (expanded INT8, before SwiGLU/resident single blocks) against a local CUDA 12.4 `sm_61` build of `stable-diffusion.cpp` `da1c031` using community FLUX.2 Klein 4B `Q6_K` and `Q4_K_M` GGUF files (same Qwen3 shards and VAE). `sd.cpp` ran CUDA for encoder, denoiser (27 segments), and 256×256 tiled VAE decode, with caps of 1.65 GiB managed GPU and 8 GiB managed host memory.

512×512, 4 Euler steps, 4 CPU threads, fresh processes:

| Prompt and runtime | Wall | Encode | Denoise | Decode | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Bookshop, Iris Lite expanded INT8 | 94.99 s | 16.0 s | 67.84 s | 9.1 s | 7.93 GiB | 599 MiB |
| Bookshop, sd.cpp Q6_K | 77.24 s | 11.49 s | 43.88 s | 15.21 s | 6.32 GiB | 1,155 MiB |
| Bookshop, sd.cpp Q4_K_M | 70.76 s | 10.71 s | 37.71 s | 15.05 s | 6.32 GiB | 1,161 MiB |
| Violin maker, Iris Lite expanded INT8 | 94.26 s | 13.9 s | 63.75 s | 13.1 s | 7.73 GiB | 599 MiB |
| Violin maker, sd.cpp Q6_K | 77.97 s | 11.59 s | 43.63 s | 15.12 s | 5.75 GiB | 1,153 MiB |
| Violin maker, sd.cpp Q4_K_M | 72.01 s | 10.89 s | 38.29 s | 15.20 s | 6.31 GiB | 1,161 MiB |

`sd.cpp` cut wall time by **18.0%** (`Q6_K`) and **24.6%** (`Q4_K_M`) vs. pre-resident Iris Lite expanded INT8, with ~1.6–2.0 GiB lower RSS and **~1.9×** higher sampled VRAM (~1,155–1,161 MiB vs. 599 MiB). With a tighter 0.60 GiB managed cap, `sd.cpp` failed CUDA Qwen3 encoding and needed CPU encoding (118.25 s wall, 1,079 MiB peak VRAM). Archive: `~/iris-lite-laptop/flux2-gguf.SINNux`.

---

## Fixed-precision VRAM controls

Controlled experiment (`f80b94e`, bookshop 512×512, seed 56, 4 steps) isolating **weight residency/VRAM caps** from **weight precision**:

1. **`sd.cpp Q4_K_M` placement & managed cap** (2,186 MiB first-eval uploads, 27 segments):

| Parameter placement and managed GPU cap | Denoise (runs) | Wall (runs) | Peak VRAM, denoise / full run |
|---|---:|---:|---:|
| Disk-backed, 0.85 GiB | 38.90 / 41.47 s | 68.77 / 69.37 s | 1,009 / 1,079 MiB |
| Disk-backed, 1.65 GiB | 41.16 / 41.19 s | 68.42 / 68.84 s | 1,161 / 1,161 MiB |
| CUDA denoiser parameters, 0.85 GiB | 38.42 s | 77.55 s | 1,021 / 1,117 MiB |
| CUDA denoiser parameters, 1.65 GiB | 37.01 / 38.75 s | 64.53 / 74.11 s | 1,161 / 1,405 MiB |

Requesting CUDA denoiser parameter residency at 1.65 GiB saved **3.30 s** of denoising on average (GPU utilization 81–86% → ~95%) at the cost of a higher VAE decode peak (1,405 MiB).

2. **Iris Lite VRAM weight caching across steps — BF16 and expanded INT8 (Dropped):**

   * **BF16 weight caching** (512×512 apple, seed 123, 4 steps, 4 OpenBLAS threads, mapped BF16 single-block weights, cache freed before decode):

   | BF16 cache budget | Wall | Denoise | Cache used | Cache hits | Upload avoided | Sampled peak VRAM |
   |---|---:|---:|---:|---:|---:|---:|
   | 0 MiB | 136.67 s | 104.72 s | 0 MiB | 0 | 0 MiB | 599 MiB |
   | 512 MiB | 139.65 s | 108.26 s | 468 MiB | 12 | 1,404 MiB | 1,051 MiB |
   | 1,024 MiB | 140.04 s | 107.23 s | 846 MiB | 24 | 2,538 MiB | 1,429 MiB |
   | 1,024 MiB (repeat) | 138.95 s | 108.60 s | 846 MiB | 24 | 2,538 MiB | 1,429 MiB |
   | 0 MiB (repeat) | 138.03 s | 107.02 s | 0 MiB | 0 | 0 MiB | 599 MiB |

   * **Expanded INT8 weight caching** (saved embeddings, 280 INT8 projections, cache freed before decode):

   | INT8 cache cap | Denoise (2 runs) | Wall (2 runs) | Peak VRAM, denoise / full run | Retained weights | Uploads skipped |
   |---|---:|---:|---:|---:|---:|
   | 0 MiB | 64.18 / 64.33 s | 77.06 / 77.00 s | 313 / 599 MiB | 0 MiB | 0 MiB |
   | 512 MiB | 63.79 / 63.62 s | 76.51 / 76.41 s | 817 / 817 MiB | 486.49 MiB | 1,459.48 MiB |
   | 1,024 MiB | 65.17 / 64.20 s | 77.88 / 77.18 s | 1,191 / 1,191 MiB | 846.83 MiB | 2,540.50 MiB |

   **Decision:** Dropped in both precisions—retaining up to 846.83 MiB skipped ~2.5 GiB of uploads but gave no speed gain in BF16 and saved **at most 0.55 s** in INT8 (while slowing down at 1,024 MiB and consuming +504 to +878 MiB of VRAM).

3. **Shared BF16 checkpoint comparison** (matching 7,751,089,152 payload bytes across both engines):

| Engine (BF16 weights) | Denoise | Wall | Peak VRAM, denoise | Peak RSS |
|---|---:|---:|---:|---:|
| Iris Lite (saved embeddings) | 98.36 s | 112.47 s | 655 MiB | 10.63 GiB |
| sd.cpp (CUDA encoding) | 95.43 s | 126.34 s | 1,255 MiB | 8.25 GiB |

At equal BF16 precision, denoising differed by **2.93 s**. In the same
engine, switching `sd.cpp` from BF16 to `Q4_K_M` cut denoising from
**95.43 s to 41.18 s (-57%)** and first-eval uploads from 8,310 to
2,186 MiB. The precision change had a much larger measured effect
than changing the VRAM budget or requesting parameter residency.
Archive: `~/iris-lite-laptop/flux2-vram-control.0ceUr3`.

---

## Full-size 4-bit MLP projection microbenchmark

Tested the first single block's MLP gate + up projection (`3072 → 18432`, 1,536 rows, 3 fresh processes × 9 timed calls, pooled medians) comparing Iris Lite INT8 (`75f618e`), 4-bit symmetric groups of 64 unpacked to INT8 on CUDA, and direct `ggml` `Q4_K` CUDA `mmq` (`sm_61`):

| Weights and execution | Wall | Host weight staging | Weight upload | Compute | Output download | Weight payload | Explicit / sampled peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Iris Lite INT8 | 179.75 ms | 6.95 ms | 18.77 ms | 106.93 ms | 39.49 ms | 54.07 MiB | 184.58 / 233 MiB |
| 4-bit groups of 64, unpack to INT8 | 168.25 ms | 3.38 ms | 9.98 ms | 110.06 ms | 39.28 ms | 28.76 MiB | 213.26 / 261 MiB |
| Direct Q4_K | 161.02 ms | 3.61 ms | 10.51 ms | 100.05 ms | 39.91 ms | 30.38 MiB | 156.38 / 211 MiB |

| Weights and execution | Gate rel L2 | Up rel L2 | SwiGLU output rel L2 |
|---|---:|---:|---:|
| Iris Lite INT8 | 1.98% | 2.18% | 5.71% |
| 4-bit groups of 64, unpack to INT8 | 8.21% | 9.10% | 16.40% |
| Direct Q4_K | 5.28% | 5.87% | 10.27% |

Direct `Q4_K` cut wall time by **10.4%**, weight payload by **43.8%**, and sampled VRAM by **22 MiB** vs. INT8. **4-bit unpack-to-INT8 was dropped:** unpacking 4-bit groups to INT8 on-device cost ~3.05 ms, used 28 MiB more VRAM than INT8, and nearly tripled SwiGLU L2 error (`16.40%` vs. `5.71%`). Archive: `~/iris-lite-laptop/flux2-4bit-mlp.4qNpnN`.

---

## Q4_K placement in within-block resident single blocks

Tested `ggml` `Q4_K` (`5db9ef6`, `sm_61`) inside the within-block resident single-block schedule (`05ba58d`, before across-block chaining) on all 20 single blocks (80 calls). `Q4_K` payloads were **45.56 MiB** per input matrix and **20.25 MiB** per output matrix (vs. ~81 MiB and ~36 MiB in INT8).

512×512, saved embeddings, 4 steps, 4 OpenBLAS threads:

| Prompt and weight placement | Denoise | CUDA single blocks | Wall | Peak VRAM, denoise / full | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Bookshop, INT8 (run 1) | 53.91 s | 33.09 s | 67.28 s | 421 / 599 MiB | 7.91 GiB |
| Bookshop, Q4_K output | 50.54 s | 30.45 s | 62.00 s | 555 / 599 MiB | 7.22 GiB |
| Bookshop, Q4_K input | 49.48 s | 31.46 s | 65.76 s | 565 / 599 MiB | 6.34 GiB |
| Bookshop, INT8 (run 2) | 49.52 s | 31.59 s | 63.96 s | 421 / 599 MiB | 7.91 GiB |
| Bookshop, Q4_K input + output | 51.23 s | 30.82 s | 63.68 s | 693 / 693 MiB | 5.63 GiB |
| Violin maker, Q4_K input | 49.38 s | 29.24 s | 64.37 s | 565 / 599 MiB | 6.34 GiB |
| Violin maker, Q4_K output | 51.84 s | 31.55 s | 64.21 s | 561 / 599 MiB | 7.22 GiB |
| Violin maker, INT8 | 52.33 s | 31.54 s | 64.24 s | 421 / 599 MiB | 7.91 GiB |

- **Input-only `Q4_K`** gave the shortest denoising time on both prompts (2.23–2.94 s faster than resident INT8) and cut peak host RSS by **~1.57 GiB** (7.91 → 6.34 GiB), while wall time stayed about even.
- **Both input and output `Q4_K`** cut host RSS further to **5.63 GiB**, but the scratch two-format adapter's separate graph buffers raised peak VRAM to **693 MiB** and slowed denoising slightly vs. input-only `Q4_K`.
- Bookshop `OPEN` remained legible across all runs. Mean absolute RGB diffs vs. resident INT8 were 9.86/255 and 13.62/255 (output-only `Q4_K`), and 15.77/255 and 17.69/255 (input-only `Q4_K`).

Archive: `~/iris-lite-laptop/flux2-resident-q4k.c40mlb`.

---

## Historical intermediate recipes and legacy sidecars

Use [Quality v1 or Fast v1](models.md) for normal inference. The commands
below reproduce intermediate checkpoints and the legacy INT8 sidecar format
used during development. Run them from the Iris Lite directory on Linux or
WSL with a fresh destination directory for each comparison.

### Compact transformer with a BF16 encoder (`--compact`)

Stores 60 quantized projections and their scales alongside the remaining
BF16 weights in one transformer Safetensors file, paired with the first
27 Qwen3 layers (layers 9, 18, and 27, 1-indexed) copied losslessly into
one BF16 encoder file (**10.12 GiB** total).

```bash
make iris-quantize
source_model=./flux-klein-4b
model=./flux-klein-4b-int8
mkdir -p "$model/transformer"
cp -RL "$source_model"/{model_index.json,tokenizer,vae} "$model/"
cp "$source_model/transformer/config.json" "$model/transformer/"
python3 pack_flux2_encoder.py "$source_model/text_encoder" "$model/text_encoder"
./iris-quantize --compact "$model/transformer/diffusion_pytorch_model.safetensors" \
  "$source_model"/transformer/diffusion_pytorch_model*.safetensors
./iris -d "$model" -p "A red apple on a wooden table" -W 512 -H 512 -o output.png
```

### Optional INT8 Qwen3 encoder (7.22 GiB)

Replaces the lossless encoder step above (requires 5.80 GiB temporary disk
space alongside the 2.90 GiB encoder). Hybrid CUDA expands the weights on
the GPU and computes projections in FP32; CPU fallback expands 256 output
rows at a time. Compact weights stay mapped even with `--no-mmap`.

```bash
python3 pack_flux2_encoder.py --int8 "$source_model/text_encoder" "$model/text_encoder"
```

### Optional INT8 double-block attention weights (6.87 GiB)

Uses the INT8 encoder above and packs an additional 40 double-block
attention matrices (Q, K, V, out) alongside the 60 compact matrices.
Hybrid CUDA expands these weights on the GPU with FP32 math.

```bash
./iris-quantize --compact-attention "$model/transformer/diffusion_pytorch_model.safetensors" \
  "$source_model"/transformer/diffusion_pytorch_model*.safetensors
```

### Legacy INT8 sidecars (`IRIS_CUDA_INT8_WEIGHTS`)

Early hybrid builds supported opt-in INT8 sidecar files layered over the
original BF16 checkpoint for single-block projections (2.29 GiB) or, with
`--double-mlp`, single-block projections plus double-block MLPs (3.11 GiB).
The sidecar is tied to the local source files and must be regenerated if
the checkpoint is moved or replaced.

```bash
make iris-quantize
model=./flux-klein-4b
sidecar="$model/transformer/iris-single-int8.safetensors"
./iris-quantize "$sidecar" "$model"/transformer/diffusion_pytorch_model*.safetensors
IRIS_CUDA_INT8_WEIGHTS="$sidecar" ./iris -d "$model" -p "A red apple on a wooden table" -W 256 -H 256 --seed 42 -o output.png
```

On compute capability 6.1, the hybrid build transposes eligible Klein 4B
INT8 input and output weights on CUDA as it streams them in single blocks.
Pass `--double-mlp` to also quantize the double-block MLP projections.
