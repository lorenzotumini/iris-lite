# Transformer attention, within-block residency, and across-block chaining

This document tracks GPU execution improvements for FLUX.2 single and double transformer blocks on the MX330 laptop. See [LOW_MEMORY_ROADMAP.md](../LOW_MEMORY_ROADMAP.md#system-map-and-terminology) for the distinction between *within-block residency*, *across-block chaining*, and *weight caching*.

- [Tiled FP32 single-block attention](#tiled-fp32-single-block-attention)
- [Tiled FP32 joint attention](#tiled-fp32-joint-attention)
- [Pascal FP32 attention tuning](#pascal-fp32-attention-tuning)
  - [Attention above 4096 tokens](#attention-above-4096-tokens)
  - [Adaptive workspace and smaller projection buffers](#adaptive-workspace-and-smaller-projection-buffers)
- [Chained INT8 single-block SwiGLU](#chained-int8-single-block-swiglu)
- [Within-block activation residency — Single blocks](#within-block-activation-residency--single-blocks)
- [Within-block activation residency — Double blocks](#within-block-activation-residency--double-blocks)
- [Across-block chaining — Single blocks & CUDA event profiling](#across-block-chaining--single-blocks--cuda-event-profiling)
- [Across-block chaining — Double blocks](#across-block-chaining--double-blocks)
- [Single-block INT8 projection split](#single-block-int8-projection-split)
- [FP32 projections at 1280](#fp32-projections-at-1280)
- [FP32 projections at smaller resolutions](#fp32-projections-at-smaller-resolutions)
- [BF16 layout integration](#bf16-layout-integration)
- [Transposed INT8 fused input weights](#transposed-int8-fused-input-weights)
- [Transposed INT8 single-block output weights](#transposed-int8-single-block-output-weights)
- [Transposed INT8 double-block MLP weights](#transposed-int8-double-block-mlp-weights)
- [INT8 weight streaming and double buffering](#int8-weight-streaming-and-double-buffering)
- [Overlapping uploads with INT8 matrix multiplication](#overlapping-uploads-with-int8-matrix-multiplication)
- [Host RAM during denoising](#host-ram-during-denoising)
- [Dropped and superseded transformer trials](#dropped-and-superseded-transformer-trials)
  - [Selective block skipping](#selective-block-skipping)
  - [Reusing block corrections across steps](#reusing-block-corrections-across-steps)

---

## Tiled FP32 single-block attention

Enabled by default (`IRIS_CUDA_ATTENTION=0` disables). Runs FLUX.2 single-block self-attention on GPU using strided batched FP32 `cublasSgemm` and a row-wise softmax kernel. Query tiles reuse the projection workspace. The usual score budget is 32 MiB, with [larger tiles on Pascal](#attention-above-4096-tokens) when space permits.

Tested at 384×384 (apple prompt, seed 123, 4 steps, 4 OpenBLAS threads) in alternating CPU, GPU, GPU, CPU order:

| Single-block attention | Wall | Denoise | Single-block attention time | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|
| CPU | 136.50 s | 102.45 s | 20.87 s | 10.49 GiB | 531 MiB |
| MX330 | 121.95 s | 80.54 s | 4.44 s | 10.65 GiB | 531 MiB |
| MX330 | 125.47 s | 81.52 s | 6.40 s | 10.73 GiB | 531 MiB |
| CPU | 139.27 s | 101.38 s | 20.42 s | 10.75 GiB | 531 MiB |

GPU attention cut average wall time by **10%** and denoising by **20%** across 80 calls (483.5 MiB explicit workspace). Max absolute error vs. OpenBLAS at 1,088 tokens / 24 heads was `1.2e-7`; 72 of 442,368 RGB channel values differed by 1/255.

---

## Tiled FP32 joint attention

Enabled by default (`IRIS_CUDA_JOINT_ATTENTION=0` disables). Uses the same tiled attention kernel for double-stream blocks, packing text and image queries consecutively.

Tested at 512×512 (apple prompt, seed 123, 4 steps, 4 OpenBLAS threads):

| Joint attention device | Wall | Denoise | Double blocks | Joint attention time | Sampled peak VRAM |
|---|---:|---:|---:|---:|---:|
| CPU | 159.86 s | 127.94 s | 46.89 s | 20.77 s | 599 MiB |
| MX330 | 138.85 s | 110.35 s | 22.43 s | 2.09 s | 599 MiB |
| MX330 | 138.22 s | 109.54 s | 22.51 s | 2.14 s | 599 MiB |
| CPU | 146.46 s | 115.42 s | 30.70 s | 10.89 s | 599 MiB |

GPU joint attention cut average full generation by **14.6 s** (20 calls, 550.3 MiB explicit workspace, max absolute error `1.5e-7` vs. OpenBLAS at 1,536 tokens, 334/786,432 channels differed by 1/255).

---

## Pascal FP32 attention tuning

At `2565cc7`, CUDA events in the shared FP32 attention routine measured
the score multiply, softmax, and value multiply separately on the MX330.
The engine used the expanded INT8 sidecar and the two transposed
single-block projections in both workloads. The attention inputs and
mathematics were FP32.

| Workload | Attention calls | QKᵀ | Softmax | Weights × V | Total |
|---|---:|---:|---:|---:|---:|
| 512×512 text-to-image, 4 steps | 100 | 4.107 s | 0.992 s | 2.716 s | 7.815 s |
| 256×256 two-reference edit, 2 steps | 50 | 1.292 s | 0.350 s | 0.929 s | 2.572 s |

### Packing queries and keys by head

The score multiply reads contiguous rows for each head. Two CUDA
kernels pack Q into the idle attention result buffer and K into the old
Q buffer. The value multiply reads interleaved V and writes its result
into the old K buffer. The transforms and result fit in the existing
scratch space for resident single blocks, joint attention, and separate
projections.
The hybrid engine selects this packing on compute capability 6.1 for
24 heads and 512–9,728 tokens. Set `IRIS_CUDA_ATTENTION_PACK_QK=0` to
compare with the interleaved layout.

A synthetic sweep timed six alternating full attention pairs per shape,
including both packing kernels. It compared Q/K packing alone with the
original tile and softmax, then checked it alongside the long-sequence
tuning. All outputs in the packing sweep matched the original bit for
bit. Screening explicit cuBLAS algorithms for the interleaved score and
value multiplies found no consistent gain.

| Tokens | Original attention | Packed Q/K only | Paired saving | Packed Q/K and long-sequence tuning |
|---:|---:|---:|---:|---:|
| 528 | 9.66 ms | 8.32 ms | 1.34 ms | — |
| 1,280 | 51.42 ms | 38.83 ms | 12.59 ms | — |
| 1,536 | 77.93 ms | 57.97 ms | 19.96 ms | — |
| 2,112 | 166.76 ms | 119.13 ms | 47.68 ms | 92.09 ms |
| 2,240 | 211.64 ms | 153.02 ms | 58.64 ms | 118.78 ms |
| 2,560 | 295.06 ms | 214.97 ms | 80.01 ms | 150.39 ms |
| 4,096 | 644.91 ms | 476.50 ms | 168.45 ms | 381.20 ms |

At 512×512, a production A/B with saved bookshop embeddings, seed 56,
four steps, and four OpenBLAS threads reduced denoising from **33.81 s to
31.89 s** (**1.93 s**, or **5.7%**). Peak sampled VRAM was 439 MiB in
denoising and 599 MiB over the whole run in both configurations. WSL
recorded zero swap I/O during denoising. The PNGs matched byte for byte.
Decode also varied in this pair, from 14.5 to 12.2 s, so the denoising
times are the direct comparison for packed attention.

### Long-sequence tiles and softmax

A synthetic sweep used alternating CUDA-event pairs at the original and
candidate tile sizes, with identical FP32 Q, K, and V for each pair.
At 1,280 and 1,536 tokens, caching each lane's scores and exponentials in
registers with the original tile saved at most 0.60 ms per call. A
128-row tile saved about 4 ms at 1,536 tokens, and the gain depended on
the sequence length. At longer lengths, both changes made a larger
difference.

| Tokens | Original query tile | Tested query tile | Original | Tuned | Paired saving |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 170 | 170 | 147.88 ms | 140.25 ms | 7.53 ms |
| 2,112 | 165 | 128 | 167.38 ms | 128.57 ms | 38.77 ms |
| 2,240 | 156 | 128 | 211.77 ms | 159.40 ms | 52.47 ms |
| 2,560 | 136 | 128 | 295.46 ms | 201.72 ms | 93.75 ms |
| 2,736 | 127 | 127 | 265.76 ms | 234.33 ms | 31.46 ms |
| 3,584 | 97 | 97 | 516.23 ms | 445.84 ms | 70.90 ms |
| 4,096 | 85 | 85 | 643.95 ms | 547.94 ms | 95.46 ms |

The 2,560-token combined trial also used warp shuffles for part of the
reduction. At the original tile, the cached variants with and without
shuffles saved 23.15 and 23.06 ms, respectively.

The long-sequence path caches scores and exponentials in registers at
2,048–9,728 tokens for 24 heads on compute capability 6.1. Above 2,048
tokens it caps the query tile at 128 rows. The [high-resolution extension](#attention-above-4096-tokens)
can use more than 32 MiB for scores within the workspace limit.
The cached softmax uses the original FP32 arithmetic and
reduction order. At the same tile size, the sweep reproduced the original
outputs exactly. Changing tile size led cuBLAS to use a different FP32
summation order at some shapes. The largest observed absolute difference
in the long-sequence tile sweep was about `3.1e-7`. Set
`IRIS_CUDA_LONG_ATTENTION=0` to compare with the original tiles and softmax.

The engine benchmark used saved bookshop embeddings, seed 56, 640×640
(2,112 tokens), two steps, and four OpenBLAS threads. After a warm-up,
fresh processes ran in original, tuned, tuned, original order.

| Workload | Denoise, original / tuned | Decode, original / tuned | Wall, original / tuned |
|---|---:|---:|---:|
| 640×640, first pair | 25.15 / 23.46 s | 27.7 / 29.6 s | 55.40 / 55.24 s |
| 640×640, reversed pair | 25.42 / 21.33 s | 28.3 / 30.2 s | 56.85 / 55.25 s |

The pairs saved **2.89 s (11.4%)** on average in denoising and **0.88 s**
over the whole run, with variation in decode and startup. All four PNGs
matched byte for byte. Sampled VRAM stayed at **557 MiB** during
denoising and **685 MiB** for the whole run. WSL recorded zero swap I/O
during the four measured denoising phases.

The 384×384 two-reference edit used two steps and seed 456. Both
references were resized to 384×384 for a 2,240-token sequence. With the
tile and softmax tuning alone, denoising fell from 28.46 to 26.66 s.
Sampled VRAM peaked at **581 MiB** in both runs, and the two PNGs matched
byte for byte. Windows CPU activity and GPU clocks were similar during
denoising. WSL recorded 45 pages of swap-out during the tuned run.

The production build with Q/K packing and long-sequence tuning
reproduced the 640×640 and two-reference PNGs byte for byte at the same
sampled VRAM peaks. In these later verification runs, denoising took
24.29 s for text-to-image and 23.65 s for the edit. The text run spent a
smaller share of denoising samples above 50% GPU utilization than the
alternating text pairs (87.6% vs. 95.4–97.4%). The edit recorded zero
swap I/O during denoising.

The production standalone single and joint CUDA interfaces were checked
with identical inputs at 12 lengths from 512 to 4,160 tokens. They
agreed exactly with each other at every length. With the tuning and
packing enabled, the outputs matched the original at 11 lengths. At
2,432 tokens they differed by at most `3.0e-7`.

`make test` passed all three FLUX.2 cases with and without the expanded
INT8 sidecar. Scripts, timings, and resource samples are in
`~/iris-lite-laptop/flux2-attention-tiles.JtUesN`.

### Attention above 4096 tokens

On 2026-12-24, a scratch build based on `95bf72c` extended the SM 6.1
attention optimizations to 4,608 tokens. A 1024×1024 image already uses
4,096 tokens. Adding even the shortest Fast prompt takes the sequence
past the previous cutoff.

The trial packed Q and K by head and added a softmax kernel holding
36 values per lane across 128 threads. The previous 32-value kernel
cannot cover a row longer than 4,096. The compiler reported no register
spills for the new kernel. The trial used 128 query rows when the other
live buffers left enough room within the configured workspace, or 64
rows when tighter. A 128-row tile takes 49.5 MiB for scores at 4,224
tokens. The old 32 MiB score budget fits 82 rows at that length.

Median CUDA event times in milliseconds per FP32 attention call, including
packing, with 24 heads of width 128 and fixed random inputs. The six
variants ran in rotating and reversed order for six rounds at 4,224 and
4,608 tokens and four rounds at the other lengths. The first four columns
of timings use the original tile size. The last two use both optimizations.

| Tokens | Original rows | Original | Packed Q/K | Cached softmax | Both | Both, 64 rows | Both, 128 rows |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,144 | 84 | 700.82 | 517.71 | 596.69 | 413.96 | 395.92 | 342.67 |
| 4,224 | 82 | 731.00 | 535.81 | 628.16 | 434.03 | 405.20 | 363.09 |
| 4,352 | 80 | 834.18 | 625.77 | 722.34 | 515.71 | 480.17 | 436.65 |
| 4,608 | 75 | 958.71 | 713.39 | 835.04 | 591.41 | 534.66 | 485.16 |

At 4,224 tokens, the 128-row variant saved 361–371 ms in each paired
round. The same 100 attention calls run in a four-step Quality generation.
Standalone and joint attention agreed exactly at 4,096, 4,097, 4,144,
4,224, 4,352, 4,608 and 4,609 tokens under the default 640 MiB budget.
Compared with both optimizations disabled, only 4,097 differed (maximum
absolute error `1.86e-7`). At 4,609 the original fallback ran.

The end-to-end check repeated the [native 1024 portrait](mx330-baseline-and-setup.md#native-quality-generation-at-512-768-and-1024)
with the saved 128-row embedding, seed 2731, four Quality steps, TAEF2,
and four OpenBLAS threads. Each budget used a fresh process for the
earlier control (`4a3c9b8`) and the scratch build. Wall time excludes
prompt encoding and warming the OS cache.

| Workspace cap | Run | Double blocks | Single blocks | Denoising | TAEF2 | Wall | Peak workspace | Sampled VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 640 MiB (default) | Control | 32.19 s | 137.02 s | 170.70 s | 24.8 s CPU | 197.59 s | 588.5 MiB | 637 MiB |
| 640 MiB (default) | Scratch | 24.51 s | 98.75 s | 124.27 s | 21.0 s CPU | 146.58 s | 588.5 MiB | 637 MiB |
| 1 GiB | Control | 32.92 s | 85.64 s | 120.61 s | 2.5 s GPU | 123.82 s | 935 MiB | 983 MiB |
| 1 GiB | Scratch | 24.89 s | 55.51 s | 81.64 s | 2.5 s GPU | 85.47 s | 935 MiB | 983 MiB |

Both scratch runs used packed Q/K and cached softmax for all 100 calls.
Each PNG matched its own control byte for byte. All runs kept 20 double
blocks resident. Only the 1 GiB runs kept all four single-block chains
resident. The laptop ran on AC with no WSL swap I/O, a maximum of 72 °C
and median active SM clocks of 1,695–1,708 MHz.

The paired attention measurements predict about 37 s saved across 100
calls, close to the 38.35 s wall-time reduction at 1 GiB. At 640 MiB,
single-block attention alone fell from 64.85 to 34.70 s. Other timings
also varied, including 3.8 s less CPU decoding, so the full 51.01 s
difference cannot be attributed to attention. Each row represents one
generation. Other prompt lengths were tested only in isolation.

The local WSL directory `~/iris-lite-laptop/scale-attention.gQ5R81` holds
`attention-4608.patch`, the scratch build, sweep, interface checks,
output and resource samples.

#### Larger images and integration

The hybrid engine now tunes attention through 9,728 tokens, enough for a
1536×1536 image and 512 text rows. The same code serves single blocks,
double blocks and separate attention calls for BF16 and compact weights.
The additional softmax kernels hold 36, 56 or 76 values per thread.
CUDA 12.4 reported no register spills on SM 6.1. Above 9,728 tokens the
original tiled implementation remains available. These initial trials
used the previous default workspace limit of 640 MiB.

On the MX330, four alternating rounds per length used fixed FP32 inputs,
24 heads of width 128 and 128 text rows. Each column adds one optimization
to the previous one. Times are median milliseconds per attention call,
including packing. The sweep timed just the attention operation.

| Equivalent side | Tokens | Original rows | Original | Packed Q/K | 128 rows | Cached softmax |
|---:|---:|---:|---:|---:|---:|---:|
| 1152 | 5,312 | 65 | 1,384.65 | 1,013.93 | 820.47 | 713.03 |
| 1280 | 6,528 | 53 | 2,251.60 | 1,405.64 | 1,225.71 | 987.60 |
| 1536 | 9,344 | 37 | 5,720.16 | 3,253.14 | 2,494.64 | 2,059.23 |

At 6,528 tokens, changing the tile size changed the output by at most
`7.53e-7`. The other two lengths matched exactly. The standalone benchmark
held extra copies of the inputs on the device for repeatability.

`make test-cuda-attention` checks the tile budget and compares joint
attention with the untuned standalone path on SM 6.1. At 4,097, 4,608,
4,609, 7,168, 7,169, 9,728 and 9,729 tokens the largest absolute error
was `2.69e-7` or less. The last case used the original path.

#### Workspace at higher resolutions

These are historical workspace estimates in MiB from `4669db4`, before
[adaptive sizing and buffer reuse](#adaptive-workspace-and-smaller-projection-buffers),
for Klein 4B with 128 text rows, no references and room for 128 query
rows. The columns describe alternative uses of one allocation. TAEF2
also needs weights and convolution scratch beyond the three feature
buffers shown.

| Side | INT8 single chain | BF16 single chain | INT8 double block | Separate INT8 input with SwiGLU | Separate INT8 input alone | TAEF2 features |
|---:|---:|---:|---:|---:|---:|---:|
| 768 | 572.8 | 669.5 | 315.3 | 427.6 | 373.2 | 432 |
| 1024 | 935.0 | 944.7 | 532.3 | 742.6 | 588.5 | 768 |
| 1152 | 1,155.0 | 1,188.0 | 664.1 | 933.9 | 719.2 | 972 |
| 1280 | 1,400.8 | 1,459.9 | 811.3 | 1,147.6 | 865.3 | 1,200 |
| 1536 | 1,970.1 | 2,089.7 | 1,152.3 | 1,642.6 | 1,203.5 | 1,728 |

The INT8 transposed layouts, panel multiplication and upload overlap
have no upper row cutoff. They require a GPU projection. With the old
640 MiB limit, the separate projection at 1024 fit only after moving
SwiGLU to the host. At 1152 the input projection itself exceeded the cap.
Shorter score tiles can rescue some double blocks but do not shrink
the single-block input accumulator.

On 2026-12-24, a scratch build allowed growth beyond 640 MiB up to
1,536 MiB if CUDA reported enough free memory plus reusable workspace.
The MX330 reported about 1,627 MiB combined. Two fresh processes generated
the same Fast prompt at 1280×1280 using 48 saved text rows, seed 2731,
one step, TAEF2 and four OpenBLAS threads. Wall times exclude the
6.0 s text encode and OS cache warm-up.

| Reserve | Peak workspace | Sampled VRAM | Peak RSS | Denoising | Decode | Wall |
|---:|---:|---:|---:|---:|---:|---:|
| 512 MiB | 855.6 MiB | 903 MiB | 5.98 GiB | 60.80 s | 29.8 s CPU | 91.64 s |
| 192 MiB | 1,384.6 MiB | 1,433 MiB | 4.29 GiB | 41.40 s | 3.9 s GPU | 46.17 s |

Both runs used 25 tuned attention calls, five resident double blocks
and 55 panel multiplications with overlapped uploads. The smaller
reserve allowed all 20 single blocks to run as one chain and the
1,214 MiB decoder to reuse the allocation. The resulting images differed
by 2.45 RGB levels on average (maximum 113, range 0–255).

These are individual trials on AC. The first run recorded 1,247 pages
of WSL swap-out and no swap-in. It also released and reallocated the
projection workspace after repeated refusals to grow. The second run
had no swap activity. Treat the times as evidence of which paths fit.

The sweep, allocation estimates, trial patch and logs are in
`~/iris-lite-laptop/scale-next.0olBP2`. The integrated build passed
all three FLUX.2 `make test` comparisons, including image-to-image.

### Adaptive workspace and smaller projection buffers

The hybrid engine allocates only what the current operation needs.
Before growing above 640 MiB, it checks free CUDA memory plus the
reusable allocation, reserves 192 MiB and caps automatic growth at
1,536 MiB. A refused request leaves the previous allocation intact.
The engine releases enlarged scratch after final decoding or context
teardown. An explicit `IRIS_CUDA_OFFLOAD_MIB` selects a fixed limit
instead. The standalone x2plus tile budget is unchanged.

After attention, only the result or the old K buffer remains live.
Both are at the start of attention scratch, so the combined activation
can overwrite Q, V and scores. The output projection then reuses the
fused input storage. This layout serves both BF16 and compact weights.

If the full INT8 input projection would exceed the available budget,
the engine processes fewer token rows at a time. Automatic mode also
prefers this layout when the full projection would require more than
1 GiB of workspace. Each chunk reuses
the INT32 accumulator and streams the weights again. The entire chain
keeps the same state offset. `make test-cuda-workspace` compares a
two-block chain at 64 and 128 MiB, including an uneven last chunk and
a budget change between blocks. Both outputs matched exactly.

MX330 trials on AC used the same saved Fast embedding, seed, threads
and TAEF2 as above. These are one-step runs with a warm OS file cache.
The first row checks automatic growth before adding row splitting.
The next two use the smaller buffers and [strip decoding](encoder-and-vae.md#taef2-decoding-in-strips).

| Native size | Workspace policy | Peak workspace | Sampled VRAM | Denoising | Decode | Wall |
|---|---|---:|---:|---:|---:|---:|
| 1280×1280 | Automatic, full projection | 1,384.6 MiB | 1,433 MiB | 41.47 s | 3.9 s | 46.67 s |
| 1280×1280 | Fixed 1,024 MiB | 982.3 MiB | 1,031 MiB | 42.23 s | 4.1 s | 47.71 s |
| 1536×1536 | Automatic | 1,411.3 MiB | 1,459 MiB | 76.29 s | 6.0 s | 83.42 s |

Both 1280 PNGs matched the earlier 192 MiB reserve run byte for byte.
All three runs kept all 20 single blocks in one chain, five double
blocks resident and all 25 attention calls tuned. WSL recorded no
swap I/O. Logs and isolated decoder checks are in
`~/iris-lite-laptop/scale-adapt.AaJBSF`.

For a pressure check, a second CUDA process held 320 MiB throughout
each 1280 run. With just the free-memory check, CUDA accepted the full
projection and total sampled usage reached 1,787 MiB. Preferring smaller
accumulators above 1 GiB reduced the peak to 1,385 MiB including the
other process. This final automatic run took 47.71 s, kept the chain
resident, decoded in strips and matched the original 1280 PNG exactly.
Sampled usage dropped to 401 MiB after decoding. WSL recorded no swap
I/O on that run. CUDA's free-memory reading alone did not guarantee a
192 MiB margin in the system-wide samples.

---

## Chained INT8 single-block SwiGLU

The INT8 resident block uses the CUDA SwiGLU epilogue. The separate CUDA input projection also uses it when the resident block cannot run and the epilogue fits. Setting `IRIS_CUDA_SINGLE_BLOCK=0` selects separate projections with CPU SwiGLU. The epilogue dequantizes Q, K, and V and runs the CPU's SwiGLU approximation on the gate and up rows. It packs the compact `[Q, K, V, SwiGLU]` output, shrinking the separate projection download at 512×512 from 162 MiB to 108 MiB (4,320 MiB saved per image).

Tested at 512×512 with saved embeddings, 4 steps, 4 OpenBLAS threads (`6fd663a` scratch):

| Prompt | Baseline denoise | Chained SwiGLU denoise | Baseline wall | Chained SwiGLU wall |
|---|---:|---:|---:|---:|
| Bookshop, seed 56, pair 1 | 65.84 s | 59.71 s | 78.62 s | 71.31 s |
| Bookshop, seed 56, pair 2 | 62.37 s | 59.99 s | 75.16 s | 72.33 s |
| Violin maker, seed 914 | 63.22 s | 59.57 s | 75.62 s | 72.60 s |

Average denoising fell by **4.05 s (6.3%)** at 599 MiB peak whole-run VRAM (313 → 319 MiB denoising VRAM, 550.3 MiB explicit workspace). Local gated MLP output differed by `5.98e-8` relative L2 (`3.81e-6` max abs); cross-mode mean absolute RGB difference was 5.57/255 (bookshop) and 13.56/255 (violin maker). Archive: `~/iris-lite-laptop/flux2-int8-swiglu.mYGTdZ`.

---

## Within-block activation residency — Single blocks

Keeps activations on CUDA from the input projection through Q/K normalization, RoPE, tiled attention, SwiGLU, and the output projection, reusing the projection weight scratch for attention. (Host AdaLN and final gated residual remain on CPU unless across-block chaining is also active.)

### FP32 single blocks (`ccb99fd`)

Streams BF16 weights and widens them to FP32 in shared scratch.

- **Isolated single block (1,536 × 3,072, 10 paired rounds):** Median latency fell from **900.1 ms** (878.5–926.5 ms) to **745.8 ms** (724.8–787.6 ms), median paired saving **144.0 ms**. Relative L2 error vs. existing hybrid was `8.88e-8`.
- **Full 512×512 images (4 steps, 4 OpenBLAS threads, INT8 off):**

| Prompt (512×512) | Existing hybrid wall / denoise / single | Within-block resident wall / denoise / single | Explicit workspace | Sampled peak VRAM |
|---|---:|---:|---:|---:|
| Apple, seed 123 | 131.99 / 107.20 / 82.62 s | 120.37 / 90.16 / 68.25 s | 550.3 → 608.0 MiB | 599 → 655 MiB |
| Violin maker, seed 914 | 147.53 / 119.94 / 92.45 s | 125.94 / 94.51 / 69.57 s | 550.3 → 608.0 MiB | 599 → 655 MiB |

Single-block time fell by **14.38 s** (apple) and **22.88 s** (violin maker), with 286 and 954 of 786,432 RGB values changing by 1/255. With a 580 MiB workspace cap, it fell back cleanly to separate operations.

### Quantized (INT8 & mixed INT8/BF16) single blocks (`496ff0b` / `05ba58d` / `36889b0`)

Uses the same resident block schedule and attention stage with streamed INT8 weights (enabled by default when both INT8 projections exist and workspace fits). Tested at 512×512 with saved embeddings (baseline already chained INT8 SwiGLU):

| Weight configuration and prompt | Baseline denoise | Resident denoise | Baseline wall | Resident wall |
|---|---:|---:|---:|---:|
| INT8, bookshop, pair 1 | 62.97 s | 49.82 s | 75.11 s | 61.43 s |
| INT8, bookshop, pair 2 | 61.01 s | 50.16 s | 74.82 s | 61.72 s |
| INT8, violin maker | 71.58 s | 52.23 s | 85.80 s | 67.24 s |
| INT8 input + BF16 output, bookshop | 71.86 s | 60.17 s | 86.55 s | 76.81 s |

- Bookshop INT8 pairs averaged a **12.00 s (19.4%)** denoising gain; the mixed INT8-input/BF16-output control saved **11.68 s (16.3%)**.
- Block workspace was **373.61 MiB** (374.00 MiB mixed); denoising VRAM rose from 319 to **421 MiB**, while whole-run peak stayed at **599 MiB**.
- Mean absolute RGB diffs vs. chained-SwiGLU baseline were 5.05/255 (bookshop), 9.06/255 (violin maker), and 3.05/255 (mixed control). Archive: `~/iris-lite-laptop/flux2-resident-int8.crHMsI`.
- *(Note: `Q4_K` placement inside within-block resident single blocks is documented in [quantization.md](quantization.md#q4_k-placement-in-within-block-resident-single-blocks).)*

---

## Within-block activation residency — Double blocks

Keeps both text and image streams on CUDA from the first AdaLN through QKV projections, QK-norm, RoPE, tiled joint attention, attention output projections, gated residuals, and both MLPs. Streams BF16 attention weights and either expanded INT8 MLP weights (`75b3eb8`) or BF16/FP32 MLP weights (`ff8396a`).

### Expanded INT8 MLPs + BF16 attention (`36889b0` → `4fc922e` → `75b3eb8`)

512×512, saved embeddings, 4 steps, 4 OpenBLAS threads (baseline already used resident INT8 single blocks):

| Prompt | Double blocks, baseline / resident | Denoise, baseline / resident | Wall, baseline / resident |
|---|---:|---:|---:|
| Bookshop, seed 56, pair 1 | 17.55 / 11.05 s | 53.09 / 44.97 s | 66.27 / 58.17 s |
| Bookshop, seed 56, pair 2 | 18.89 / 11.95 s | 56.63 / 49.13 s | 72.49 / 64.60 s |
| Violin maker, seed 914 | 18.64 / 11.99 s | 57.10 / 50.28 s | 71.86 / 64.76 s |

Saved **6.70 s (36.5%)** in double blocks and **7.48 s (13.5%)** in denoising on average, using **201.60 MiB** of block workspace (421 MiB denoising peak, **599 MiB** whole-run peak, host RSS dropped from 7.91 to **7.73 GiB**). Relative L2 error after the first double block was 0.034% (image) and 0.0052% (text); cross-mode mean absolute RGB diffs were 6.73/255 (bookshop) and 12.69/255 (violin maker). In the `75b3eb8` integration check, bookshop denoising fell from 54.14 s to 45.75 s (190 MiB cap fell back cleanly). Archives: `~/iris-lite-laptop/flux2-resident-double.kgFItn`, `~/iris-lite-laptop/flux2-double-merge.beIG1x`.

### FP32 double blocks (`ff8396a`)

512×512 bookshop, seed 56, saved embeddings, 4 steps, 4 OpenBLAS threads (444 FP32 projections, 80 resident single blocks):

| Pair | Double blocks, baseline / resident | Denoise, baseline / resident | Wall, baseline / resident |
|---|---:|---:|---:|
| First | 27.67 / 17.37 s | 103.82 / 88.69 s | 123.47 / 110.67 s |
| Second | 27.71 / 19.57 s | 104.46 / 90.27 s | 123.31 / 114.70 s |

Denoising saved **14.66 s (14.1%)** on average (9.22 s in double blocks) using **275.56 MiB** block workspace (655 MiB sampled VRAM peak, 608.0 MiB explicit workspace, 550/786,432 channels differed by 1/255). Archive: `~/iris-lite-laptop/flux2-fp32-resident-double.oLhRHK`.

---

## Across-block chaining — Single blocks & CUDA event profiling

Eliminates the host boundary *between* consecutive single blocks by computing the shared AdaLN modulation once per step and running CUDA AdaLN + gated residual kernels while keeping the 18 MiB `[1536, 3072]` state on GPU across all 20 single blocks (`IRIS_CUDA_SINGLE_CHAIN=0` disables). At 512×512, this removes 19 round-trips per step (2,736 MiB across 4 steps) for 18 MiB + 36 KiB extra workspace.

### Monitored INT8 reruns (`967c5e3` / `121821d`)

512×512, saved embeddings, 4 steps, 4 OpenBLAS threads (baseline already had resident single and double blocks):

| Prompt | Single blocks, baseline / chained | Denoise, baseline / chained | VAE decode, baseline / chained | Wall, baseline / chained |
|---|---:|---:|---:|---:|
| Bookshop, seed 56, pair 1 | 34.49 / 30.33 s | 46.76 / 42.81 s | 12.0 / 12.8 s | 62.03 / 57.54 s |
| Bookshop, seed 56, pair 2 | 34.00 / 29.80 s | 46.25 / 42.43 s | 12.4 / 12.6 s | 60.91 / 57.14 s |
| Violin maker, seed 914 | 34.04 / 30.20 s | 46.29 / 42.35 s | 12.9 / 12.0 s | 61.27 / 56.38 s |

Saved **4.07 s** in single blocks, **3.90 s (8.4%)** in denoising, and **4.38 s (7.1%)** overall. Sampled denoising VRAM was 421 → **439 MiB** (whole-run peak **599 MiB**, RSS ~7.72–7.73 GiB, zero WSL swap I/O, median GPU clock 1,708 MHz). Mean absolute RGB diffs were 5.93/255 (bookshop) and 6.81/255 (violin maker).

### CUDA event phase profile (bookshop, cumulative across 80 single and 20 double blocks)

The CUDA events cover selected phases in separate instrumented runs. Host staging measures the CPU copy from mapped weights to pinned memory and varied across processes. The profiled baseline also spent 2.80 s on CPU single-block AdaLN and modulation and 0.33 s on the CPU gated residual.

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

A control isolating only the host round-trip (both modes using CUDA AdaLN/residual and single modulation per step) measured **30.232 s** chained vs. **31.722 s** with per-block round trips (**1.49 s** transfer + sync saving, byte-identical PNGs). Archives: `~/iris-lite-laptop/flux2-block-boundary-rerun.RQ62Q4`, `~/iris-lite-laptop/flux2-block-boundary.BlDRlC`.

### Default across text and reference routes (`6d860d5`) & unified parameterization (`8bc094b`)

`6d860d5` unified single-block chaining across text-to-image, single-reference, and multi-reference routes and enabled FP32 single-block chaining as well:

| Projection path (bookshop 512×512, saved embeddings) | Single blocks, baseline / chained | Denoise, baseline / chained | Wall, baseline / chained | Sampled peak VRAM, baseline / chained |
|---|---:|---:|---:|---:|
| Expanded INT8 | 36.93 / 29.91 s | 50.66 / 42.37 s | 67.35 / 57.70 s | 599 / 599 MiB |
| FP32 | 74.68 / 64.74 s | 94.64 / 85.56 s | 107.86 / 106.89 s | 655 / 681 MiB |

`8bc094b` subsequently parameterized the CUDA single-block runner
(`iris_cuda_offload_single_block` with `iris_cuda_single_block_t`) and unified
the FLUX.2 forward pass (`flux_forward_internal`) across text-to-image,
single-reference editing, and multi-reference conditioning.

### Refactor audit

In the refactor checks, FP32 peak device workspace fell from 626 to 554 MiB
for 512×512 text-to-image and from 581 to 521 MiB for 256×256 generation with
two references. The shared layout reuses input projection scratch for the
combined attention and MLP output once the first GEMM has finished. Both
checks reproduced the pre-refactor PNG byte for byte. The expanded INT8
text-to-image and two-reference checks also matched their prior PNGs exactly.

A two-step FP32 single-reference edit at 448×448 chained both steps at
624.2 MiB of device workspace under the 640 MiB cap (CUDA 12.4, WSL2,
Windows driver 582.66). During denoising
the GPU reached at least 50% utilization in 94% of samples, with a
1,695 MHz median clock in those samples and zero WSL swap-ins. The
single-reference route can resize the input to the output dimensions.
With both images at 512×512 and 512 text tokens, the chain would
require about 686 MiB. That edit attempt fell back to separate
operations and timed out. These checks cover workspace and execution
routes under WSL2.

The audit restored the resident FP32 block's eligibility for smaller
projection shapes. The standalone projection cutoff had also been applied
to FP32 here during parameterization. A 512-token, 128-channel synthetic
block reproduced its exact result before the refactor and after the
correction, with both zero and one text row. The refactored build rejected
both cases. Empty text or image segments can omit their RoPE tables.

All three standard FLUX.2 regressions passed on the corrected build in
both FP32 and expanded INT8. Logs and probes are in
`~/iris-lite-laptop/flux2-refactor-audit.Y0D4lH`.

## Across-block chaining — Double blocks

A scratch build at `2df75e0` kept both streams and the step's modulation
on CUDA across consecutive double blocks. The existing per-block device
layout already had room for this state. Chaining used the same workspace,
projections, attention, and residual kernels. It skipped four host round
trips per step and read the state back before the single blocks. At
512×512 and four steps this avoided 576 MiB of activation transfers.

On the MX330, each bookshop denoising step used the same incoming states
for an untimed warm-up and four timed passes in per-block, chained,
chained, per-block order. This gave eight adjacent pairs per precision
across four steps. Every pass produced byte-identical text and image
states. The final bookshop PNGs matched the stock build's PNGs. The
timed scope was the five double blocks, including weight loading and
staging.

An INT8 two-reference edit at 256×256 chained both steps through the
normal CLI path and reproduced the stock PNG byte for byte.

| Projection path | Median saving per step | Paired range | Four-step estimate |
|---|---:|---:|---:|
| Expanded INT8 | 110 ms | 14 to 1,578 ms | 0.44 s |
| FP32 | 59 ms | −1,426 to 136 ms | 0.24 s |

Two INT8 per-block passes and two FP32 chained passes took about 1.5 s
longer than their other passes. The range includes them. The estimates
multiply the paired medians by four. Keep the existing per-block schedule
on this hardware. Double blocks already run AdaLN and both residuals on
CUDA, so chaining removes transfers and synchronization. The single-block
change also moved CPU work to CUDA.

Scripts and resource logs are in `~/iris-lite-laptop/flux2-double-chain.IYpmvr`.

## Single-block INT8 projection split

The scratch profiler at `2df75e0` timed each INT8 projection with CUDA
events around activation quantization, weight upload, GEMM, and the
epilogue. Host staging measures the CPU copy from mapped weights to
pinned memory. The engine used its default resident single-block
schedule, the production double-block schedule, and the expanded INT8
sidecar.

| Workload and projection | GEMM dimensions (rows × input × output) | Calls | Host staging | Weight upload | Activation quantization | GEMM | Epilogue |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512×512 text-to-image, input | 1,536 × 3,072 × 27,648 | 80 | 4.992 s | 2.258 s | 0.056 s | 12.214 s | 0.504 s |
| 512×512 text-to-image, output | 1,536 × 12,288 × 3,072 | 80 | 2.477 s | 1.033 s | 0.301 s | 5.743 s | 0.072 s |
| 256×256 two-reference edit, input | 1,280 × 3,072 × 27,648 | 40 | 1.933 s | 1.136 s | 0.024 s | 5.091 s | 0.210 s |
| 256×256 two-reference edit, output | 1,280 × 12,288 × 3,072 | 40 | 0.701 s | 0.514 s | 0.126 s | 2.416 s | 0.030 s |

The 512×512 bookshop run used saved embeddings and four steps. The
two-reference edit used two steps. The input projection accounted for
68% of single-block INT8 GEMM time in both cases. Both PNGs matched
the stock build's PNGs byte for byte. Host staging varied across
processes. The figures are phase timings from instrumented runs.

As a first same-precision test, the resident GEMM microbenchmark
partitioned the fused input projection over rows or output channels.
It used deterministic INT8 inputs at both measured shapes, the same
cuBLAS compute mode as the engine, CUDA events, and eight alternating
pairs per variant. Each split reproduced the unsplit INT32 accumulators
exactly.

| Partition | Median saving at 1,536 rows | Median saving at 1,280 rows |
|---|---:|---:|
| Two row groups | 1.87 ms | 0.47 ms |
| Four row groups | 2.61 ms | −16.53 ms |
| Two output-channel groups | 1.28 ms | −1.58 ms |
| Four output-channel groups | 2.65 ms | 2.52 ms |

The four-way channel split varied from −0.95 to +10.81 ms at 1,536
rows and from −2.84 to +5.72 ms at 1,280 rows. Its median saving at
1,536 rows projects to about 0.21 s across the 80 input projections
before any integration effects. Keep the existing unsplit GEMM.
The profiler and partition test are in the same scratch archive.

## FP32 projections at 1280

On 2026-12-25 a short MX330 benchmark at `1a59f2a` used 6,912 rows
(1280 square plus 512 text rows), deterministic synthetic BF16 weights
and resident FP32 inputs. Wall times include staging, upload, widening,
SGEMM and synchronization. Each shape ran one warm-up and two passes in
opposite orders. Values are the mean milliseconds per call.

| Projection | Stock TN | Transpose while widening, NN | Overlap uploads with TN panels | Explicit algorithm 1 |
|---|---:|---:|---:|---:|
| 3,072 → 27,648 | 1,904.7 | 1,371.1 | 1,853.3 | 4,713.9 |
| 12,288 → 3,072 | 869.7 | 621.5 | 780.3 | 2,106.0 |

Algorithm 0 was unsupported. The NN layout used the same weight buffer
and 32 MiB staging allowance as stock. In a separate check, both full
NN output matrices matched stock byte for byte. Across 80 calls of each
shape, the two timing passes suggest 61.5–63.5 s of potential savings
against the [403.01 s BF16 run](mx330-baseline-and-setup.md#original-bf16-and-quality-at-1280).
This is an isolated estimate. No engine change or image run was made.
Scratch sources and logs are in `~/iris-lite-laptop/fp32-1280.RPHwmX`.

## FP32 projections at smaller resolutions

On 2026-12-25 the MX330 follow-up at `dfceac3` repeated the stock TN
and transposed NN tests above with 512 text rows. Each projection ran
one warm-up per layout and four timed pairs in alternating order. Times
are means in milliseconds including staging, upload, widening and SGEMM.

| Square size | Total rows | Fused input TN → NN (ms) | Output TN → NN (ms) | Combined time reduction | Estimated saving over 4 steps |
|---|---:|---:|---:|---:|---:|
| 256 | 768 | 282.7 → 242.6 | 126.5 → 108.5 | 14.2% | 4.6 s |
| 512 | 1,536 | 488.6 → 380.9 | 213.8 → 198.0 | 17.6% | 9.9 s |
| 768 | 2,816 | 826.3 → 615.8 | 357.5 → 291.3 | 23.4% | 22.1 s |

All six synthetic output matrices matched stock byte for byte. At 512,
the output projection alone lost two of four pairs, but the fused input
won all four and accounted for 87% of the mean saving. The estimates
assume 20 single blocks per step. No full generation was timed.
Scratch sources and logs are in `~/iris-lite-laptop/fp32-small.DvUAO7`.

## BF16 layout integration

On SM 6.1, the resident Klein 4B single block now transposes both BF16
weight matrices while widening them to FP32 at 768 or more combined
tokens. Text, image and reference tokens all count. The fused input
streams 3,072 weight rows at a time and the output streams 1,024.
Both reuse the same 32 MiB staging allowance and FP32 weight buffer.
Set `IRIS_CUDA_TRANSPOSED_BF16=0` to restore the previous layout.

On 2026-12-25 the MX330 ran the 512×512 regression prompt with seed
123, four steps, four OpenBLAS threads, 512 text rows and the original
VAE. The previous binary and the integrated build produced identical
PNG files. All 160 eligible projections used the new layout.
The 256×256 reference edit also used all 160 transposed projections.
The 64×64 test stayed on the original layout. All three passed `make test`.

| Metric | Previous | Transposed |
|---|---:|---:|
| Single blocks | 63.33 s | 52.08 s |
| Total denoising | 82.79 s | 71.11 s |
| Wall time including text and decode | 107.90 s | 93.77 s |
| Peak CUDA workspace | 554 MiB | 554 MiB |
| Sampled peak VRAM | 603 MiB | 603 MiB |

This was one pair of runs. Compilation overlapped part of the baseline
and text encoding took 14.8 versus 11.6 s. The most useful comparison
is the 11.24 s reduction in single-block time (17.8%). Neither run
swapped pages in. Logs are in `~/iris-lite-laptop/bf16-layout.FFX05B`.
`make test-cuda-layout` checks both projection shapes against the
original layout at the 768-token threshold without a checkpoint.

The same `project_bf16_device` path was subsequently extended to resident
Klein 4B double-block BF16 MLPs (`3072×9216` in 3,072-row chunks and
`9216×3072` in 1,024-row chunks, `rows >= 768`). In a paired 512×512
four-step saved-embedding check (`IRIS_CUDA_TRANSPOSED_BF16=0` vs. `1`,
TAEF2 decode, four OpenBLAS threads), double-block time fell from
**18.31 to 16.40 s** (-10.5%) and total denoising fell from **82.07 to
66.48 s** across all **220** transposed BF16 projections (160 single + 60
double), producing a **byte-identical PNG** at unchanged 554.0 MiB peak
workspace. `make test-cuda-layout` verifies all four BF16 shapes and all
three BF16 `run_test.py` checks passed.

## Transposed INT8 fused input weights

The MX330 scratch build at `3afaf2c` tested three representations for
the 3,072 → 27,648 fused QKV/MLP input projection. The stock path
uses the checkpoint's row-major weight order and cuBLAS TN. The
candidate stores the same signed INT8 values in the transposed memory
order and uses cuBLAS NN. A third layout swaps the operands and writes
the accumulators in feature-major order.

The resident-input microbenchmark screened the default and explicit
cuBLAS algorithms for each layout. It checked the fastest two supported
variants per layout against every stock INT32 accumulator, then measured
ten alternating pairs per variant. Both NN cases below used the default
cuBLAS algorithm.

| Rows | Stock TN, median | Transposed weights NN, median | Median paired saving |
|---|---:|---:|---:|
| 1,536 | 151.604 ms | 62.529 ms | 89.249 ms |
| 1,280 | 126.978 ms | 52.347 ms | 74.131 ms |

The best explicit algorithm in the stock layout saved 11.216 ms at
1,536 rows. The best feature-major case saved 11.385 ms before any
epilogue changes. All shortlisted cases matched the stock accumulators
exactly.

For the full-generation prototype, each streamed weight chunk goes into
the idle INT32 accumulator buffer. A CUDA tile transpose writes it into
the existing weight buffer before GEMM. This reuses the loaded sidecar
and the projection workspace. An instrumented warm-up measured
**5.090 s** for 80 fused input GEMMs and **1.097 s** for their 240
chunk transposes. The earlier stock profile measured **12.214 s** for
the same 80 input GEMMs. [CUDA 12.4 cuBLAS GEMM interface](https://docs.nvidia.com/cuda/archive/12.4.0/cublas/index.html#cublasgemmex)

The text-to-image runs used saved bookshop embeddings, seed 56,
512×512, four steps, and four OpenBLAS threads. After the warm-up,
fresh processes ran in stock, transposed, transposed, stock order,
with phase instrumentation disabled.

| Workload | Single blocks, stock / transposed | Denoise, stock / transposed | VAE decode, stock / transposed | Wall, stock / transposed |
|---|---:|---:|---:|---:|
| 512×512, first pair | 30.57 / 25.86 s | 43.07 / 38.45 s | 18.1 / 12.7 s | 64.79 / 56.01 s |
| 512×512, reversed pair | 31.72 / 24.18 s | 46.34 / 37.13 s | 19.7 / 14.7 s | 68.56 / 53.98 s |

The two text pairs saved **6.13 s (19.7%)** on average in the single
blocks and **6.91 s (15.5%)** across denoising. Decode varied across
the runs. The single-block timings give the most direct estimate of
the fused projection change. Sampled VRAM stayed at **439 MiB** during
denoising and **599 MiB** for the whole run. WSL recorded zero swap I/O
during denoising in these four runs. Every bookshop PNG matched stock
byte for byte.

The 256×256 two-reference pair reproduced the stock PNG byte for byte.
The first transposed process took 23.36 s in denoising compared with
17.67 s for stock. During the transposed run Windows CPU activity rose
and WSL recorded 18,566 pages of swap-out. The share of denoising GPU
samples at 50% utilization or higher fell from 95% to 66%.

The edit was checked again in one process. Each step restored the same
incoming single-block state for a warm-up and four timed passes in
transposed, stock, stock, transposed order. The four pairs saved
**1.25 s per step** on average in the single blocks (range **1.00–1.50 s**),
about 2.50 s across two steps. The states and final PNG matched stock
byte for byte. WSL recorded zero swap I/O in the measured passes. Both
ordinary edit runs reached **387 MiB** sampled VRAM.

The prototype is enabled with `IRIS_TRIAL_TRANSPOSED_FUSED=1` in the
scratch build. Scripts, timings, and resource samples are in
`~/iris-lite-laptop/flux2-fused-gemm.fGYDBo`.

### Transposed fused projection integration

The hybrid build defaults to the transposed layout on CUDA compute
capability 6.1 for the Klein 4B fused `3072 → 27648` INT8 input projection
at 512 or more tokens. The resident and separate projection schedules use
the same upload and GEMM routine, including when SwiGLU runs on the CPU.
The sidecar stores the original INT8 values and scales. The transposition
reuses the existing device workspace and pinned staging. Set
`IRIS_CUDA_TRANSPOSED_FUSED=0` to select the original layout. If cuBLAS
rejects the NN configuration, the routine reloads the weights in their
original layout and uses TN for subsequent fused input projections in
that process.

A synthetic sweep on the MX330 reproduced all INT32 accumulators with
both layouts. For the Klein 4B shape, the median paired GEMM-only saving
was 14.5 ms at 256 tokens and 30.8–149.2 ms across the tested sizes from
512 to 2,560 tokens. The real prototype spent about 13.7 ms per projection
on transposition. The synthetic Klein 9B shape (`4096 → 36864`) saved
5.2–12.0 ms across 512 to 1,536 tokens before transposition. These results
set the default eligibility bound for this layout.

The integration pair at 512×512 reproduced the prototype PNG byte for
byte with the default and original layouts. Sampled peaks were 439 MiB
during denoising and 599 MiB over the whole run in both cases. This pair
saved 2.98 s in single blocks with variable Windows CPU load. The
alternating prototype runs above give the performance estimate. The
integrated default also reproduced the two-reference 256×256 PNG byte
for byte at 387 MiB sampled peak VRAM.

A 170 MiB workspace cap selected separate projections with GPU SwiGLU.
That schedule executed 40 transposed fused projections over two steps
and reproduced the original-layout PNG. Injecting
`CUBLAS_STATUS_NOT_SUPPORTED` into the first NN call triggered a single
retry in the original layout and also reproduced the PNG. With
`IRIS_CUDA_SINGLE_BLOCK=0`, the separate CUDA projections executed 40
transposed calls with CPU SwiGLU and reproduced their original-layout
PNG. `make test` passed all three FLUX.2 cases with and without the
expanded INT8 sidecar. The shape sweep and integration logs are in
`~/iris-lite-laptop/flux2-fused-merge.m8wNQo`.

## Transposed INT8 single-block output weights

The output projection (`12288 → 3072` in Klein 4B) uses the same tiled
CUDA transpose and cuBLAS NN multiply as the fused input projection.
Each streamed chunk uses the idle INT32 accumulator as temporary
storage. The output accumulator allows 18 MiB per chunk at 1,536 tokens
and 15 MiB at 1,280 tokens. The original layout streams in chunks up to
32 MiB. Both paths use the same pinned staging and device workspace.

A scratch benchmark at `814ccb7` used the production upload routine and
the default cuBLAS algorithm on the MX330. After warm-up, each of two
processes timed 20 alternating pairs at each shape with deterministic
INT8 inputs. It compared all INT32 accumulators with the original
layout. The timings cover host staging, transfer, transposition, and
GEMM. The table shows medians from the second process.

| Tokens | Original GEMM | Transposed GEMM | Original streamed | Transposed streamed | Median paired saving |
|---:|---:|---:|---:|---:|---:|
| 1,536 (512×512 text-to-image) | 72.945 ms | 25.743 ms | 89.909 ms | 50.530 ms | 39.193 ms |
| 1,280 (256×256 two-reference edit) | 60.578 ms | 21.533 ms | 77.625 ms | 47.230 ms | 30.169 ms |

The first process saved 38.884 and 29.973 ms per projection at the
respective shapes. A resident GEMM sweep found savings of about 11–12 ms
with the best explicit algorithm in the original layout and 37–45 ms
with the default NN algorithm in the transposed layout.

A streamed size sweep measured a 4.165 ms slowdown at
256 tokens and savings of 6.136 ms at 512, 8.420 ms at 528, 14.459 ms at
768, 20.436 ms at 1,024, 54.260 ms at 2,048, and 69.907 ms at 2,560.
The hybrid build selects this layout on compute capability 6.1 at 512 or
more tokens for the measured shape in both resident and separate CUDA
projections. Set `IRIS_CUDA_TRANSPOSED_OUTPUT=0` to select the original
layout. A cuBLAS configuration rejection disables the transposed layout
for that projection role and retries with the original layout.

The engine benchmark used saved bookshop embeddings, seed 56, 512×512,
four steps, and four OpenBLAS threads with the fused input transpose
enabled in both configurations. After a warm-up, fresh processes ran in
original, transposed, transposed, original order.

| Workload | Single blocks, original / transposed | Denoise, original / transposed | Wall, original / transposed |
|---|---:|---:|---:|
| 512×512, first pair | 24.37 / 21.57 s | 36.37 / 33.51 s | 54.07 / 51.52 s |
| 512×512, reversed pair | 23.84 / 21.67 s | 37.26 / 33.70 s | 54.76 / 53.27 s |

The pairs saved **2.49 s (10.3%)** on average in the single blocks and
**3.21 s (8.7%)** across denoising. Whole-run timings include variable
process startup and decode. The four PNGs matched byte for byte.
Sampled VRAM stayed at **439 MiB** during denoising and **599 MiB** for
the whole run. WSL recorded zero swap I/O during denoising, Windows CPU
use ranged from 21.5% to 27.4% by run median, and active GPU clocks had a
median of 1,708 MHz in each run.

The 256×256 two-reference edit used two steps and seed 456. The two PNGs
matched byte for byte and sampled VRAM peaked at **387 MiB** in both
runs. Denoising took 15.13 s with the original layout and 15.44 s with
the transposed layout. WSL recorded 20,275 pages of swap-out during the
transposed run. This pair verified parity and memory use.

The edit was checked again in one process. Each step restored the same
incoming single-block state for a warm-up and four timed passes in
transposed, original, original, transposed order. All four comparisons
were faster with the transposed layout, with savings of **0.28–0.78 s**
per step (mean **0.47 s**). WSL recorded some swap I/O around three
pairs. The pair with zero sampled swap I/O saved **0.43 s**. The
single-block sequence outputs and final PNG matched byte for byte.

With `IRIS_CUDA_SINGLE_BLOCK=0`, the separate CUDA path and CPU SwiGLU
reproduced the previous PNG at 64×64. A test that injected
`CUBLAS_STATUS_NOT_SUPPORTED` into the first transposed output GEMM
reproduced the same PNG and still used the transposed fused input path
for all 40 blocks. `make test` passed all three FLUX.2 cases with and
without the expanded INT8 sidecar. Scripts, timings, and resource
samples are in `~/iris-lite-laptop/flux2-output-gemm.g4OXEt`.

---

## Transposed INT8 double-block MLP weights

The MX330 experiment at `cc1850b` reused the single-block CUDA transpose
for the two gate/up projections (3,072 → 9,216) and the down projection
(9,216 → 3,072). It streamed the same INT8 weights, transposed each chunk
using the idle accumulator and changed the cuBLAS multiply from TN to NN.
The checkpoint, scales, pinned staging and workspace sizes stayed fixed.

### Streamed projection timings

The first sweep used three warm-up pairs and 12 timed pairs per shape,
alternating which layout ran first. Times include CPU staging, upload,
transpose and synchronized GEMM. CUDA events timed the GEMM separately.
Positive values below are median **milliseconds saved per projection**
including the transpose. Rows are counted separately for image and text.

| Rows | Gate or up | Down |
|---:|---:|---:|
| 48 | −6.76 | −8.58 |
| 128 | −4.81 | −6.59 |
| 256 | −1.41 | −2.57 |
| 512 | 4.01 | 3.22 |
| 768 | 9.15 | 11.39 |
| 1,024 | 15.30 | 16.52 |
| 2,048 | 36.23 | 40.27 |

At 1,024 rows the gate/up GEMM fell from 33.41 to 13.70 ms while
staging and upload including transposition rose from 12.92 to 17.41 ms.
Short prompts could not recover that extra cost. A seven-pair sweep
covered 16 lengths from 512 to 2,048. A final 12-pair check included
384 and 448 rows. At 576 rows the first gate/up trial lost 6.71 ms,
then saved 6.70 and 6.33 ms on repeat. All 60 shape checks matched
every INT32 accumulator exactly.

### Engine comparison

The scratch hybrid build selected the new layout on SM 6.1 at 512 or
more rows, in both resident and separate projections. The baseline set
`IRIS_CUDA_TRANSPOSED_DOUBLE_MLP=0` in the same binary. Both kept the
single-block optimizations. At 512×512 this transposed 15 image
projections per step and left the 128-row Quality and 48-row Fast text
streams alone. The edit added a 512×512 reference, doubling the image
rows from 1,024 to 2,048.

All runs used seed 831, four OpenBLAS threads and TAEF2. Generation
reused saved raincoat embeddings. The [raincoat edit](encoder-and-vae.md#adaptive-conditioning-checks)
encoded both the prompt and the reference each time. Cells show
**original / transposed** seconds. Generation times average two warm
pairs per model. The edit is a single pair. Its log reports total
denoising time without the block breakdown.

| Workload | Double blocks | Denoising | Wall | Sampled peak VRAM, both |
|---|---:|---:|---:|---:|
| Quality, two steps | 4.23 / 3.76 | 12.11 / 11.66 | 13.76 / 13.36 | 363 MiB |
| Fast, one step | 2.00 / 1.80 | 5.80 / 5.67 | 7.46 / 7.46 | 345 MiB |
| Quality edit, two steps | — | 22.01 / 20.78 | 47.00 / 46.82 | 569 MiB |

With A for original and B for transposed, Quality ran ABBA, then AB
and BA. Exclude the first AB (cold first step, 12.50 versus 6.29 s
on the second step of A) and the later AB with swap traffic. The edit
ran BA. Fast's fresh AB also had swap traffic. After advising Linux to
release inactive model pages and warming the target weights, Fast ran
BAAB with saved embeddings. These warm pairs and the edit had zero WSL
swap I/O, AC power, median active GPU clocks of 1,708 MHz and peak
temperatures up to 69 °C. Windows CPU use averaged 20–40% per denoising
phase. No GPU sampling gap exceeded 0.22 s during denoising.

All 16 PNGs matched byte for byte within their respective workloads.
Double-block time fell by about 11% for Quality and 10% for Fast.
Fast's small denoising saving disappeared in wall-time variance. The
edit saved 1.23 s in denoising, but text and reference encoding together
took 1.1 s longer with the trial enabled. The trial patch, scripts,
raw logs and CSVs are in `~/iris-lite-laptop/double-layout.E2rYnP` on WSL.

### Double-block MLP integration

The hybrid build now enables this layout on SM 6.1 for the two Klein 4B
INT8 MLP shapes above. The 512-row cutoff applies independently to the
image and text streams. Reference rows count toward the image stream.
Both resident blocks and separate CUDA projections use the same selection
logic. If cuBLAS rejects the layout, Iris retries with the original weights
and disables only the double-block transpose for the rest of the process.
Set `IRIS_CUDA_TRANSPOSED_DOUBLE_MLP=0` to force the original layout.

On the MX330 the integrated build reproduced the original 512×512
PNGs byte for byte, with 30 transposed MLP projections for two-step
Quality and 15 for one-step Fast. Disabling the new layout reproduced
the Fast PNG and kept single-block transposition active. Separate CUDA
projection checks matched the original outputs at 256, 511, 512, 1,024
and 2,048 rows in both directions. Injecting `CUBLAS_STATUS_NOT_SUPPORTED`
for each direction verified the retry and preserved both single-block
settings. All three BF16 `make test` comparisons passed. Logs and the
test harness are in `~/iris-lite-laptop/double-merge.JAXbub` on WSL.

---

## INT8 weight streaming and double buffering

The [earlier upload trial](mx330-baseline-and-setup.md#double-buffered-weight-upload-dropped)
overlapped CPU staging with transfers. The INT8 layout at `3462186`
also gives the GPU independent work during each transfer. It can
transpose the previous chunk of the same matrix.

### Two-step profile

On the MX330, 512×512 Quality with 128 text rows streamed 6,300 MiB
through 140 INT8 projections over two steps. The 80 single-block and
30 image MLP projections transposed 5,490 MiB. The 30 text MLPs kept
their original layout. Attention projections with FP32 activations
and BF16 text input weights are outside this table.

| CUDA event measurements, summed per projection | Serial | Two streams |
|---|---:|---:|
| Upload | 2.153 s | 2.150 s |
| Transpose | 0.936 s | 0.956 s |
| Time with both running | 0.000 s | 0.850 s |
| Gaps between operations | 0.587 s | 0.042 s |
| First upload through last upload or transpose | **3.676 s** | **2.299 s** |
| Matrix multiplication | 3.216 s | 3.226 s |

CUDA events measured both streams against a common origin. The elapsed
upload and transpose time counts overlapping intervals once and includes
gaps. CPU copies into pinned memory took 1.072 / 1.268 s on the host
clock and can run concurrently with the GPU. Adding those times or
the host's synchronization waits would double-count work.

The prototype split the existing 32 MiB pinned allocation into two
slots and borrowed two slots in the idle INT32 accumulator until the
matrix multiplication. CUDA events release each host slot after upload
and each device slot after transpose. This allows CPU staging, upload
and transpose to proceed on three different chunks within one matrix.
It requires no next-layer prefetch.

For the 81 MiB fused input, median staging through transpose took
48.92 ms with the current schedule, 50.35 ms with smaller serial
chunks, and 42.92 ms with two host slots alone. A separate upload
stream took 31.42, 29.27 and **28.22 ms** with 16, 8 and 4 MiB caps.
Chunks were rounded down to whole tiles within the available workspace.
All four projection shapes produced identical weight bytes across
the variants. Medians use eight rounds with rotating order.

### Quality generation

Separate runs without profiling used the hybrid CUDA 12.4 build on WSL,
four OpenBLAS threads, seed 831, saved 128-row raincoat embeddings,
512×512 and TAEF2. Wall time includes startup and decode. Prompt
encoding was skipped. The two-stream variant used the 4 MiB cap.

| Steps | Schedule in run order | Single blocks | Double blocks | Denoising | Wall |
|---:|---|---:|---:|---:|---:|
| 4 | Serial | 15.509 s | 7.832 s | 23.922 s | 25.64 s |
| 4 | Two streams | 12.774 s | 7.285 s | **20.588 s** | **22.08 s** |
| 4 | Two host slots, one stream | 14.407 s | 7.671 s | 22.771 s | 24.42 s |
| 2 | Two streams | 6.388 s | 3.659 s | **10.364 s** | **12.12 s** |
| 2 | Serial | 7.647 s | 3.805 s | 11.781 s | 13.31 s |

Two streams saved **12–14% of denoising time** in these pairs. Two
host slots alone saved 0.54 and 0.52 s in separate two-step comparisons
with reversed order. All PNGs matched byte for byte at each step count.
The table runs peaked at 4.14 GiB RSS, 314 MiB device workspace and
363 MiB sampled VRAM. Windows CPU use averaged 26–31% during denoising
on AC power with no WSL swap activity. An earlier four-step pair was
excluded because Windows CPU use averaged 64% during the serial run.

Scratch sources, traces and logs are in
`~/iris-lite-laptop/staging.Onxy9M` on WSL.

### Overlapped upload integration

The full-matrix schedule uses a 4 MiB cap. The newer
[panel schedule](#int8-panel-integration) sets chunk sizes by output
width. Quality, Fast and reference-image paths share the upload routine.
Set `IRIS_CUDA_OVERLAP_UPLOADS=0` to keep transposition
and serialize the transfers. The extra stream and events are created
on first use. If setup fails, uploads stay serial. After an error during
overlap the engine drains both streams and retries serially if both
synchronized successfully. The existing cuBLAS layout retry still applies.

On the MX330, byte comparisons passed with upload overlap enabled,
disabled, and with failures injected during event creation and during
the third upload. Both double-block MLP directions matched the original
layout at 256, 511, 512, 1,024 and 2,048 rows. Simulated cuBLAS layout
rejections and all three BF16 `make test` comparisons passed.
With the same saved embeddings, the integrated two-step Quality run
used overlap for all 110 transposed projections, reproduced the reference
PNG and took 10.354 s to denoise. Peak workspace remained 314 MiB and
sampled VRAM peaked at 363 MiB. Fast and INT8 edits were not rerun.
Checks and logs are in `~/iris-lite-laptop/overlap.AnluA6` on WSL.

---

## Overlapping uploads with INT8 matrix multiplication

The next MX330 prototype starts computing before the whole matrix
arrives. Each group of output channels (a panel) uses the entire input
dimension, so each output keeps the same reduction. The original weight
buffer holds two incoming panels and one transposed panel. The accumulator
now holds results throughout. CUDA uploads the next panel while cuBLAS
writes the current results into their final columns.

An initial run produced a different PNG because the host could overwrite
the last pinned slot before its upload finished. The corrected prototype
waits for the copy stream before returning from each projection. This
race was confined to the scratch code. All corrected PNGs matched the
reference byte for byte.

### Projection measurements

Six rounds in rotating order timed CPU staging through synchronized
GEMM, with synthetic INT8 inputs at 1,152 single-block and 1,024 image
rows. The baseline already overlapped uploads and transposes. Each
tested width reproduced the complete INT32 accumulator exactly.

| Projection | Output channels per panel | Baseline median | Panel median |
|---|---:|---:|---:|
| Single fused input | 512 | 75.99 ms | 58.24 ms |
| Single output | 256 | 33.35 ms | 27.88 ms |
| Image MLP gate/up | 768 | 24.86 ms | 19.23 ms |
| Image MLP down | 384 | 24.20 ms | 20.02 ms |

A second sweep found that 128-channel panels slowed all four shapes.
It also found competitive widths of 512 for single output and 384 for
gate/up. The engine trial used the table widths throughout.

### Two-step Quality comparison

Same saved prompt, seed 831, 512×512 and TAEF2 as above. Both schedules
used the same scratch binary. Times are baseline / panel in seconds.

| Run order | Single blocks | Double blocks | Denoising | Wall |
|---|---:|---:|---:|---:|
| Panel first | 6.450 / 5.482 | 3.780 / 3.562 | 10.661 / 9.365 | 12.52 / 11.20 |
| Baseline first, uneven Windows load | 6.345 / 5.912 | 3.533 / 3.760 | 10.120 / 10.163 | 11.89 / 11.87 |
| Baseline first, repeated from idle | 6.406 / 5.503 | 3.612 / 3.607 | 10.304 / 9.470 | 12.17 / 11.07 |

Windows CPU use during denoising averaged 33.5 / 32.3%, 21.7 / 42.5%
and 29.9 / 27.3% respectively. The two pairs with comparable load
averaged **10.48 / 9.42 s** of denoising. Including the uneven pair
gives **10.36 / 9.67 s**. All ran on AC without WSL swap activity at
4.14 GiB RSS, 314 MiB workspace and 363 MiB sampled VRAM.

A separate CUDA event trace of the 110 eligible projections measured
1.52 s of the 2.18 s of uploads concurrent with matrix multiplication
and 0.18 s concurrent with transposition. The trace used 2,960 GEMMs
and averaged 57% Windows CPU use. Its wall time is excluded.

Single blocks account for most of the gain. Prototype sources and runs are in
`~/iris-lite-laptop/overlap.AnluA6` on WSL.

### INT8 panel integration

The hybrid engine now uses the table widths for the four eligible
projection shapes on SM 6.1. The existing 512-row cutoff applies to
each stream separately. Short text projections keep their previous
schedule. Each matrix multiplication writes directly into the full
INT32 result with the original row stride. The engine waits for the
last upload before the caller can reuse pinned memory.

Set `IRIS_CUDA_INT8_PANELS=0` to keep overlapped transposition with
one full GEMM. Disabling overlapping uploads or the relevant transposed
layout also disables panels for that projection. On a panel failure the
engine disables panels for the process and drains both CUDA streams.
If both synchronize successfully, it reloads the full matrix and
overwrites the entire partial result. The existing serial upload and
original-layout retries remain available.

The [standalone CUDA test](../debug/test_int8_panels.cu) compares
INT32 results with panels off and on without loading a checkpoint.
Both single-block directions matched at 511, 512, 1,072, 1,152 and
2,176 rows. Both double-block MLP directions matched at 511, 512,
1,024 and 2,048 rows. Rejecting the third GEMM in a fused input and
an MLP down projection verified the full retry and subsequent calls.
All 20 cases passed on the MX330. Separate checks passed for both
opt-outs and the three BF16 `make test` comparisons.

The integrated two-step Quality run at 512×512 used panels for all
110 eligible projections. With the same saved embeddings and seed 831,
the PNG matched the earlier full-matrix result byte for byte. Peak
RSS was 4.14 GiB, device workspace was 314 MiB and sampled peak VRAM
was 363 MiB. Windows CPU use averaged 93% and 89% during denoising
in the two validation runs, so the speed comparison above uses the
earlier controlled experiment. Fast and INT8 edits were covered at
the projection level only. Logs are in `~/iris-lite-laptop/panels.XnuTDd`
on WSL.

---

## Host RAM during denoising

The hybrid FLUX.2 loader kept about 1 GiB of private copies of weights
already present in the mapped Klein 4B checkpoint. This affected both the
original BF16 and compact INT8 models. The shared input, output and
modulation matrices remain in their original precision in both models.

| Private weights in the previous hybrid loader | Size | New mmap behavior |
|---|---:|---|
| Image, context and output projections | 139.5 MiB | Use the mapped BF16 tensors directly on the hybrid GPU path. |
| Extra BF16 copies of double and single modulation | 270 MiB | Remove the unused copies. |
| Expanded FP32 double, single and final modulation | 612 MiB | Widen BF16 rows into the existing host workspace for FP32 matrix-vector products. |

The CPU and hybrid paths project the activated timestep once for each
stream per forward pass. Chained and separate single blocks share the
same shift, scale and gate. The eager loader and native Metal modulation
path retain FP32 weights. No checkpoint conversion is required.

**Tile size affects rounding.** With four OpenBLAS 0.3.26 threads on this
laptop, 256-row tiles changed individual FP32 results by up to 0.0000115
in a replay and the four-step PNG by 5.77/255 mean absolute RGB error.
At 512 rows (6 MiB for 3,072 input columns) the replay and the four-step
PNG matched the untiled baseline byte for byte. Other BLAS implementations
may use different reduction orders.

MX330 under WSL, compact 6.87 GiB INT8 model, saved bookshop embedding,
seed 56, four steps at 512×512. The baseline was `9031bfb`. Each column
represents one process with no observed swap.

| Metric | Before | Mapped weights |
|---|---:|---:|
| Peak process RSS | 5.46 GiB | 4.47 GiB |
| Peak anonymous RSS during denoising | 1,568 MiB | 552 MiB |
| Resident transformer file pages | 3,886 MiB | 3,886 MiB |
| Transformer load | 3.4 s | 1.7 s |
| Denoising | 38.38 s | 40.36 s |
| VAE decode | 13.6 s | 16.6 s |
| Total reported by CLI | 56.3 s | 59.4 s |

The memory saving came from fewer private allocations. The same file
pages remained resident at the peak. Even the unchanged VAE varied by
3 seconds, so this pair alone cannot establish the speed impact.

To isolate the compute cost, a CPU replay used the four actual modulation
matrices and synthetic input vectors. After warmup, six pairs alternated
the order of the pre-expanded and tiled paths. FP32 outputs matched byte
for byte. The median paired overhead was 19.4 ms per forward pass, about
0.08 s for four distilled steps. This estimate excludes model loading.

All three fresh-prompt FLUX.2 `make test` PNGs matched the previous compact
INT8 outputs byte for byte. Peak RSS fell from 5.49 to 4.50 GiB at 512×512,
5.48 to 4.49 GiB for the 256×256 reference edit and 5.53 to 4.53 GiB at
64×64. Neither suite used swap.

The original BF16 model also produced identical PNGs with
`IRIS_CUDA_SINGLE_CHAIN=0` (64×64, one step, same saved embedding).
Peak anonymous RSS during denoising fell from 1,707 to 685 MiB. WSL
showed some memory pressure and the resident model pages differed
substantially between processes. Use this pair only to check the
unchained path and private allocations.

Archive in `~/iris-lite-laptop/flux2-denoise-ram.VUSxib`.

---

## Dropped and superseded transformer trials

### Selective block skipping

**Decision (2026-12-23).** Keep all blocks and use `--steps 3` for a
faster Quality run. At roughly equal denoising time, three full passes
preserved the portrait and shop lettering much better than the tested
four-pass shortcut. The engine is unchanged.

A scratch hybrid CUDA build of `a0d9dff` ran Quality at 512×512 on the
MX330 with TAEF2, four OpenBLAS threads and saved 128-row embeddings.
We used the [raincoat and flower shop prompts](mx330-baseline-and-setup.md#one-step-klein-on-the-mx330)
with seeds 831 and 122 respectively. The portrait determined the block
choices. The shop used the same choices without retuning.

**Measuring changes.** For the portrait, we recorded the inputs and
outputs of each of the five double blocks (D0–D4) and twenty single
blocks (S0–S19) on all four steps. We measured image and text separately
even in the shared single-block sequence. For each stream we computed
the L2 norm of the update divided by the input norm. We also measured
direction change by centering each token across channels, computing
one minus cosine similarity before and after the block, and averaging
over tokens. The extra CUDA readbacks were confined to the profile run,
which reproduced the original PNG exactly.

| Image update relative to input | Step 1 | Step 2 | Step 3 | Step 4 |
|---|---:|---:|---:|---:|
| S8 | 20.9% | 36.5% | 39.8% | 40.0% |
| S9 | 20.9% | 36.0% | 38.8% | 40.0% |
| S10 | 27.8% | 36.2% | 36.8% | 37.2% |

S9 and S8 made the smallest first-step image updates. S8–S10 were
the three smallest on steps 2–4. Even a small change in direction can
affect later attention and the next step's input. The profile measures
how much a block changes its own input. Only a run with that block
removed tests the effect on the generated image.

**Skip schedules.** A skipped block passed its input through unchanged
and skipped weight loading. Timed runs retained one CUDA chain per
step. We checked the executed block counts in the engine logs.

- **Middle** skipped S8–S10 at every step.
- **Early** skipped single blocks {1,3,6,8,10,12}, {1,5,8,10}, {1,9},
  then none. **Late** reversed those sets. Each removed 12 of 100 calls.
- **Ranked** targeted the cost of three full passes. We removed D1
  and six of S1–S18 per step using the smallest mean direction change
  across the two streams. The single-block sets were {1,7,8,9,10,11},
  {1,2,7,8,9,10}, {1,2,8,9,10,11} and {1,2,5,8,9,10}. This left 16
  double and 56 single calls versus 15 and 60 for three full passes.

| Schedule | Portrait denoise (s) | Portrait RGB MAE | Shop denoise (s) | Shop RGB MAE |
|---|---:|---:|---:|---:|
| Four full steps | 21.45 / 23.69 | 0 | 25.53 | 0 |
| Three full steps | 16.97 / 16.82 | 22.08 | 15.94 | 23.62 |
| Middle | 20.01 | 39.26 | 24.68 | 45.42 |
| Early | 22.88 | 52.99 | — | — |
| Late | 20.57 | 33.97 | — | — |
| Ranked | 17.03 | 65.68 | 16.01 | 67.30 |

RGB MAE measures pixel differences from each four-step image on a
0–255 scale. For visual quality, the ranked run severely distorted the
face and umbrella and lost the shop sign and bicycle geometry. Middle
kept recognizable subjects but changed the portrait and misspelled
“BLOOM”. Early disrupted the umbrella and added a cup. Late retained
more of the layout but damaged the face and hands. Three steps retained
the main composition and readable lettering in these examples.

Sampled peak VRAM stayed at 363 MiB. Peak host RSS fell from 4.14 GiB
to 3.46 GiB for Ranked because some mapped weights went unused on every
step. Both four-step controls matched their archived outputs. Transformer
pages were warmed before timing, no WSL swap activity was recorded, and
median active clocks were 1,708–1,721 MHz. Windows load varied and the
shop runs slowed down late in the series. These are spot checks, so
small speed differences are inconclusive. The two examples do not test
other skip schedules, trained pruning or reuse of earlier block outputs.

Scratch patch, measurements, commands and images are in
`~/iris-lite-laptop/skip.pf7rSX` on WSL.

### Reusing block corrections across steps

**Decision (2026-12-23).** Keep `--steps 3` as the faster Quality option.
Reusing earlier work preserved the portrait where skipping the same
blocks destroyed it. Three full passes were faster in both spot checks,
used less VRAM and stayed closer to the four-step images.

We repeated the [block skipping setup](#selective-block-skipping) in a
scratch build of `d0d3af9`. We profiled the portrait, selected a schedule
and tested it unchanged on the shop. The profile and both pairs of
three- and four-step controls reproduced their archived PNGs exactly.

**What carries over?** For each block we recorded its correction
Δ = output − input on each of four full passes. We measured image and
text tokens separately. The table shows image-token error
`‖Δprevious − Δcurrent‖₂ / ‖Δcurrent‖₂`. Zero means exact reuse.
At 100%, the local error is as large as omitting the correction entirely.
The profile includes extra CUDA readbacks and is excluded from timings.

| Block or range | 1 → 2 | 2 → 3 | 3 → 4 |
|---|---:|---:|---:|
| D4 | 33% | 49% | 32% |
| S9 | 95% | 107% | 91% |
| S19 | 53% | 68% | 62% |
| S3–S19 combined | 74% | 78% | 64% |

D4 had the lowest individual image error on all three transitions.
Its consecutive corrections had cosine similarity of 0.94–0.96, yet
reusing just D4 changed the face and the grip on the umbrella. S9 made
one of the smallest updates in the earlier trial, but that update was
hard to predict from the previous step.

**Timed runs.** Steps 1 and 3 saved the correction. Steps 2 and 4 added
it to the new input in place of running those blocks. To approach the
cost of three steps, we cached the output of S19 minus the input to S3
as one FP32 tensor on CUDA. This removed 34 single-block calls, leaving
46 single and 20 double calls with one CUDA chain per step. The matched
skip control removed the same calls and added nothing.

| Schedule | Portrait denoise (s) | Portrait RGB MAE | Shop denoise (s) | Shop RGB MAE |
|---|---:|---:|---:|---:|
| Four full steps | 21.80 | 0 | 20.58 | 0 |
| Three full steps | 14.71 | 22.08 | 15.61 | 23.62 |
| Reuse S3–S19 | 16.06 | 30.06 | 16.90 | 33.76 |
| Reuse S3–S19 × 0.72 | 16.65 | 29.86 | — | — |
| Skip S3–S19 | 16.53 | 72.88 | — | — |
| Reuse D4 only | 19.66 | 24.09 | — | — |

RGB MAE measures distance from the four-step pixels on a 0–255 scale.
With reuse, the portrait and umbrella remained recognizable and the
shop retained its layout, though the lettering was less clear than at
three steps. Skipping alone produced a texture with no recognizable
portrait. The best scalar fits to the S3–S19 image corrections on the
original trajectory were 0.735 and 0.703 for steps 2 and 4. Applying
0.72 to the whole cached tensor softened the portrait with little change
in pixel error.

The single-block cache used 13.5 MiB (1,152 × 3,072 FP32 values).
Sampled peak VRAM rose from 363 to 377 MiB with host RSS near 4.14 GiB.
D4 used a host buffer of the same size, reaching 4.15 GiB RSS at
363 MiB VRAM. All transformer pages were warm, WSL swap counters stayed
flat and median active GPU clocks were 1,708–1,721 MHz. One timing per
case limits conclusions about small differences. These results cover
two prompts and this four-step schedule.

Scratch sources, commands, profiles and images are in
`~/iris-lite-laptop/reuse.7dvoBw` on WSL.

### Chained FP32 double-block MLPs (Superseded)

Before full within-block double-block residency, a prototype kept only each double-block MLP (gate/up → SwiGLU → down) on GPU, avoiding ~3.52 GiB of intermediate transfers across 40 calls at 512×512 (4 steps, 4 OpenBLAS threads, INT8 off):

| Prompt and seed | Separate wall | Chained wall | MLP time, separate / chained | Sampled peak VRAM |
|---|---:|---:|---:|---:|
| Apple, 123 | 131.53 s | 130.36 s | 13.05 / 14.17 s | 599 MiB |
| Violin maker, 914 | 133.81 s | 131.99 s | 15.53 / 11.04 s | 599 MiB |

**Decision:** Superseded—saved only 1.17–1.82 s on its own; full [within-block double-block residency](#within-block-activation-residency--double-blocks) replaced it and saved 14.66 s (FP32) / 7.48 s (INT8).

### Prefetching the next single-block projection (Dropped)

Tested a second CUDA stream copying the entire 72 MiB single-block output-projection matrix while the fused input GEMM was in flight (512×512 apple, seed 123, 4 steps, 4 OpenBLAS threads, saved embeddings, 768 MiB workspace cap):

| Metric | Existing chunked upload | Prefetch (2nd stream) |
|---|---:|---:|
| Wall time | 105.50 s | 103.93 s |
| Denoising | 91.97 s | 90.34 s |
| Single blocks | 70.34 s | 68.39 s |
| Peak explicit device workspace | 608.0 MiB | 680.0 MiB |
| Peak sampled GPU memory | 655 MiB | 727 MiB |
| Additional pinned host staging | 0 MiB | 72 MiB |

Isolated single-block median latency was 733.57 ms (chunked) vs. 735.51 ms (separate-stream prefetch). **Decision:** Dropped—saved only **1.57 s (1.5%)** while costing +72 MiB VRAM and +72 MiB pinned staging. Archive: `~/iris-lite-laptop/flux2-prefetch.QLYp5W`.
