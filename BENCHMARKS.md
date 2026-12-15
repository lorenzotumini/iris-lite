# Iris Lite benchmarks (chronological index)

This file is the **chronological experiment index** for Iris Lite. For topic-grouped navigation, current architecture, and the optimization coverage matrix, see [LOW_MEMORY_ROADMAP.md](LOW_MEMORY_ROADMAP.md).

The original full chronological log is available with `git show 6d860d5:BENCHMARKS.md`.

## Historical & multi-GPU milestones

| Date | Experiment | Topic note | Key result |
|---|---|---|---|
| 2026-02-06 | Upstream Apple Silicon M3 Max baseline & MPS optimizations | [SPEED.md](SPEED.md) | 512×512 in 7.5 s (MPS monolithic batch, Qwen3 GPU, VAE GPU) |
| 2026-10-31 | Upstream CUDA comparison (`c08d239` vs. `ff97831`, RTX 5060 Ti & 8 GiB Ampere) | [Historical comparisons](docs/historical-comparisons.md#historical-upstream-cuda-comparison-2026-10-31) | Upstream faster when resident; fork streaming & VAE handling crucial for tight VRAM |
| 2026-11-29 | Integrated device CUDA on 8 GiB Ampere & 16 GiB RTX 5060 Ti (1024×1024) | [Historical comparisons](docs/historical-comparisons.md#device-cuda-integration-on-8-gib-and-16-gib-gpus-2026-11-29) | FLUX.2 1024×1024 in 6.1 s (16 GiB) / 10.7 s (8 GiB streamed, 6.48 GiB VRAM) |

## MX330 2 GiB laptop series (WSL2, FLUX.2 Klein 4B)

| Date / Order | Experiment | Topic note | Key result |
|---|---|---|---|
| 2026-11-29 | Laptop GEMM probes (OpenBLAS vs. MX330 vs. Intel Iris Plus DirectML) & Windows/WSL copy latency | [MX330 baseline](docs/mx330-baseline-and-setup.md#fp32-matrix-operations) | MX330 full round-trip 1.6–2.3× faster than CPU; ~3.0–3.2 GB/s PCIe 3.0 ×4 |
| 2026-11-29 | First WSL offload & 256×256 full-image baseline (`ba4a548`) | [MX330 baseline](docs/mx330-baseline-and-setup.md#first-wsl-offload-implementation-and-full-image-baseline) | 579 CUDA projections; wall time cut 39–42% vs. CPU (192.4 s → 111.6–118.2 s) |
| 2026-11-30 | 256×256 & 384×384 profiles (4 vs. 8 BLAS threads) + CUDA projection breakdown (`e09f97b`) | [MX330 baseline](docs/mx330-baseline-and-setup.md#resolution-and-thread-scaling-256256-and-384384) | 4 OpenBLAS threads cut denoising 16–20%. SGEMM and CPU attention were the largest costs. |
| 2026-11-30 | Double-buffered weight upload (`f193420`) | [MX330 baseline](docs/mx330-baseline-and-setup.md#double-buffered-weight-upload-dropped) | Saved 2.54 s in projections. Whole-generation time was essentially flat. |
| 2026-11-30 | Tiled FP32 single-block attention (`IRIS_CUDA_ATTENTION`) | [Block residency & chaining](docs/block-residency-and-chaining.md#tiled-fp32-single-block-attention) | -10% wall / -20% denoising at 384×384 (531 MiB VRAM) |
| 2026-12-01 | Tiled FP32 VAE decode (`IRIS_CUDA_VAE`) | [Encoder & VAE](docs/encoder-and-vae.md#tiled-fp32-vae-decode) | Decode cut 69% (~29.5 s → ~9.3 s) at 599 MiB VRAM |
| 2026-12-01 | Tiled FP32 double-block joint attention (`IRIS_CUDA_JOINT_ATTENTION`) | [Block residency & chaining](docs/block-residency-and-chaining.md#tiled-fp32-joint-attention) | Saved 14.6 s full generation at 512×512 (599 MiB VRAM) |
| 2026-12-01 | BF16 projection weight caching in VRAM | [Quantization](docs/quantization.md#fixed-precision-vram-controls) | Caching 846 MiB skipped 2.5 GiB of uploads. Wall time rose and peak VRAM reached 1,429 MiB. |
| 2026-12-01 | INT8 single-block projections (`iris-quantize`, 40 matrices, 2.29 GiB) | [Quantization](docs/quantization.md#int8-single-block-projections) | -24% 512×512 wall time vs. FP32 (599 MiB VRAM) |
| 2026-12-01 | INT8 double-block MLP projections (`--double-mlp`, 60 matrices, 3.11 GiB) | [Quantization](docs/quantization.md#int8-double-block-mlp-projections) | -9.6% wall time, -28.8% double-block time, RSS 8.9 → 8.2 GiB |
| 2026-12-01 | Chained FP32 double-block MLPs | [Block residency & chaining](docs/block-residency-and-chaining.md#chained-fp32-double-block-mlps-superseded) | Saved 1.17–1.82 s before full double-block residency replaced it. |
| 2026-12-02 | FP32 within-block single-block activation residency (`ccb99fd`) | [Block residency & chaining](docs/block-residency-and-chaining.md#fp32-single-blocks-ccb99fd) | Saved 14.4–22.9 s in single blocks (9–15% wall), VRAM 599 → 655 MiB |
| 2026-12-03 | Qwen3 padding skip & exact FP32 embedding reuse (`-e`, `0c055ca` / `660215c`) | [Encoder & VAE](docs/encoder-and-vae.md#qwen3-padding-skip-and-exact-embedding-reuse) | Padding skip saved 2.0–2.8 s. Loading embeddings saved about 14 s with a byte-identical PNG. |
| 2026-12-04 | Qwen3 projection profile (`d016e2f`) | [Encoder & VAE](docs/encoder-and-vae.md#qwen3-projection-profile-mlp-chaining-dropped) | Estimated MLP chaining savings from activation transfers were about 0.64 s. |
| 2026-12-04 | Next single-block projection prefetch (2nd CUDA stream) | [Block residency & chaining](docs/block-residency-and-chaining.md#prefetching-the-next-single-block-projection-dropped) | Saved 1.57 s (1.5%) and added 72 MiB each of VRAM and pinned staging. |
| 2026-12-04 | Chained FP32 VAE residual blocks | [Encoder & VAE](docs/encoder-and-vae.md#chained-fp32-vae-residual-blocks-dropped) | Saved 0.43 s in blocks and 0.63 s in decode. |
| 2026-12-07 | Two, three, and four denoising steps (`eeb6a7e`) | [MX330 baseline](docs/mx330-baseline-and-setup.md#two-three-and-four-denoising-steps) | 3 steps -20.4% wall, 2 steps -41.3% wall at identical VRAM |
| 2026-12-07 | Four-step FLUX.2 GGUF comparison (`sd.cpp` Q6_K / Q4_K_M vs. Iris Lite INT8) | [Quantization](docs/quantization.md#four-step-flux2-gguf-comparison) | `sd.cpp` Q4_K_M reduced wall time by 24.6% against pre-resident INT8 and used about 1.9× its VRAM. |
| 2026-12-08 | Fixed-precision VRAM controls (`75f618e`, based on `f80b94e`) | [Quantization](docs/quantization.md#fixed-precision-vram-controls) | INT8 weight caching saved at most 0.55 s. BF16 denoising differed by 2.93 s between engines. |
| 2026-12-08 | Full-size 4-bit MLP projection microbenchmark (`6fd663a`) | [Quantization](docs/quantization.md#full-size-4-bit-mlp-projection-microbenchmark) | Direct `Q4_K` -10.4% time / -43.8% payload vs. INT8; unpack-to-INT8 dropped |
| 2026-12-08 | Chained INT8 single-block SwiGLU (`7ef15b5` / `496ff0b`) | [Block residency & chaining](docs/block-residency-and-chaining.md#chained-int8-single-block-swiglu) | Saved 4.05 s (6.3%) denoising at 599 MiB VRAM. Kept in the resident runner and eligible separate CUDA projections. |
| 2026-12-08 | Within-block quantized single-block residency (`05ba58d`, enabled on 2026-12-10 in `36889b0`) | [Block residency & chaining](docs/block-residency-and-chaining.md#quantized-int8--mixed-int8bf16-single-blocks-496ff0b--05ba58d--36889b0) | Saved 12.00 s (19.4%) denoising at 599 MiB peak VRAM |
| 2026-12-10 | `Q4_K` placement in within-block resident single blocks (`04d10ab`) | [Quantization](docs/quantization.md#q4_k-placement-in-within-block-resident-single-blocks) | Input-only `Q4_K` cut RSS by ~1.57 GiB & shaved 2.2–2.9 s denoising |
| 2026-12-10 | Within-block double-block residency (INT8 MLP `4fc922e`/`75b3eb8` & FP32 `ff8396a`) | [Block residency & chaining](docs/block-residency-and-chaining.md#within-block-activation-residency--double-blocks) | Saved 7.48 s (13.5%) INT8 denoising & 14.66 s (14.1%) FP32 denoising |
| 2026-12-11 | CUDA block profiling & across-block single-block chaining (`967c5e3` / `121821d` / `6d860d5` / `8bc094b`) | [Block residency & chaining](docs/block-residency-and-chaining.md#across-block-chaining--single-blocks--cuda-event-profiling) | Saved 3.90 s (8.4%) in monitored INT8 denoising. FP32 saved 9.94 s in single blocks in one text-to-image pair. |
| 2026-12-12 | Shared FLUX.2 forward and CUDA runner refactor audit | [Refactor audit](docs/block-residency-and-chaining.md#refactor-audit) | FP32 512×512 text-to-image workspace fell from 626 to 554 MiB with an identical PNG. FP32 448×448 editing chained at 624.2 MiB. |
| 2026-12-12 | Across-block double-block chaining | [Double-block chaining](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks) | Paired median savings project to 0.44 s INT8 and 0.24 s FP32 over four steps. Kept the per-block schedule on the MX330. |
| 2026-12-12 | Single-block INT8 input and output projection profiling | [Projection split](docs/block-residency-and-chaining.md#single-block-int8-projection-split) | The fused input projection took 68% of single-block INT8 GEMM time in text-to-image and two-reference editing. |
| 2026-12-12 | Transposed INT8 weight layout for the fused input projection | [Transposed weights](docs/block-residency-and-chaining.md#transposed-int8-fused-input-weights) | Saved 6.13 s in 512×512 single blocks and 1.25 s per step in a paired two-reference check, with byte-identical PNGs. |
| 2026-12-12 | Default transposed INT8 fused input on Pascal SM 6.1 | [Integration](docs/block-residency-and-chaining.md#transposed-fused-projection-integration) | Enabled for the Klein 4B fused shape starting at 512 tokens, with identical PNGs and the same sampled VRAM in text-to-image and two-reference editing. |
| 2026-12-15 | Transposed INT8 single-block output on Pascal SM 6.1 | [Output projection](docs/block-residency-and-chaining.md#transposed-int8-single-block-output-weights) | Saved 2.49 s in single blocks and 3.21 s in denoising at 512×512 with identical PNGs and 599 MiB peak VRAM. |
| 2026-12-15 | Head-major Q/K and long-sequence tiled attention on Pascal SM 6.1 | [Attention tuning](docs/block-residency-and-chaining.md#pascal-fp32-attention-tuning) | Packed Q/K saved 1.93 s denoising at 512×512. The long-sequence tile and softmax tuning saved 2.89 s at 640×640 and 1.80 s in a 384×384 two-reference edit. PNGs and peak sampled VRAM matched in each comparison. |
| 2026-12-15 | End-to-end MX330 baseline before compact checkpoints (`52938b0`) | [Full generation](docs/mx330-baseline-and-setup.md#end-to-end-baseline-before-compact-checkpoints) | FP32 / expanded INT8 wall times were 119.23 / 67.66 s at 512×512 (two pairs) and 157.47 / 97.76 s at 640×640 (one pair), with encoding and decode. |
| 2026-12-15 | Standalone compact INT8 Klein 4B transformer | [Compact INT8](docs/quantization.md#compact-int8-checkpoint) | 4.15 GiB transformer with byte-identical CUDA images to the expanded sidecar in text-to-image and two-reference editing. Full 512×512 run peaked at 7.92 GiB RSS and 599 MiB sampled VRAM. |
