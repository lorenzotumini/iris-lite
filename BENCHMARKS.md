# Iris Lite benchmarks (chronological index)

This file is the **chronological experiment index** for Iris Lite. For topic-grouped navigation, current architecture, and the optimization coverage matrix, see [LOW_MEMORY_ROADMAP.md](LOW_MEMORY_ROADMAP.md).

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
| 2026-11-30 | 256×256 & 384×384 profiles (4 vs. 8 BLAS threads) + CUDA projection breakdown (`7d979ff`) | [MX330 baseline](docs/mx330-baseline-and-setup.md#resolution-and-thread-scaling-256256-and-384384) | 4 OpenBLAS threads cut denoising 16–20%; SGEMM + CPU attention identified as top targets |
| Early Dec | Double-buffered weight upload (`e09f97b`) | [MX330 baseline](docs/mx330-baseline-and-setup.md#double-buffered-weight-upload-dropped) | Dropped: -2.54 s in projections, no end-to-end gain |
| Early Dec | Tiled FP32 single-block attention (`IRIS_CUDA_ATTENTION`) | [Block residency & chaining](docs/block-residency-and-chaining.md#tiled-fp32-single-block-attention) | -10% wall / -20% denoising at 384×384 (531 MiB VRAM) |
| Early Dec | Tiled FP32 VAE decode (`IRIS_CUDA_VAE`) | [Encoder & VAE](docs/encoder-and-vae.md#tiled-fp32-vae-decode) | Decode cut 69% (~29.5 s → ~9.3 s) at 599 MiB VRAM |
| Early Dec | Tiled FP32 double-block joint attention (`IRIS_CUDA_JOINT_ATTENTION`) | [Block residency & chaining](docs/block-residency-and-chaining.md#tiled-fp32-joint-attention) | Saved 14.6 s full generation at 512×512 (599 MiB VRAM) |
| Early Dec | BF16 projection weight caching in VRAM | [Quantization](docs/quantization.md#fixed-precision-vram-controls) | Dropped: caching 846 MiB skipped 2.5 GiB upload, no speed gain, VRAM 599 → 1,429 MiB |
| Early Dec | INT8 single-block projections (`iris-quantize`, 40 matrices, 2.29 GiB) | [Quantization](docs/quantization.md#int8-single-block-projections) | -24% 512×512 wall time vs. FP32 (599 MiB VRAM) |
| Early Dec | INT8 double-block MLP projections (`--double-mlp`, 60 matrices, 3.11 GiB) | [Quantization](docs/quantization.md#int8-double-block-mlp-projections) | -9.6% wall time, -28.8% double-block time, RSS 8.9 → 8.2 GiB |
| Early Dec | Chained FP32 double-block MLPs | [Block residency & chaining](docs/block-residency-and-chaining.md#chained-fp32-double-block-mlps-superseded) | Superseded: saved 1.17–1.82 s; replaced by full double-block residency |
| Early Dec | FP32 within-block single-block activation residency (`ccb99fd`) | [Block residency & chaining](docs/block-residency-and-chaining.md#fp32-single-blocks-ccb99fd) | Saved 14.4–22.9 s in single blocks (9–15% wall), VRAM 599 → 655 MiB |
| Early Dec | Qwen3 padding skip & exact FP32 embedding reuse (`-e`, `5fe9e3d` / `660215c`) | [Encoder & VAE](docs/encoder-and-vae.md#qwen3-padding-skip-and-exact-embedding-reuse) | Padding skip saved 2.0–2.8 s; `-e` reuse skipped ~14 s encode byte-identically |
| Early Dec | Qwen3 projection profile (`660215c`) | [Encoder & VAE](docs/encoder-and-vae.md#qwen3-projection-profile-mlp-chaining-dropped) | Dropped MLP chaining: would save only ~0.64 s; kept separate |
| Early Dec | Next single-block projection prefetch (2nd CUDA stream) | [Block residency & chaining](docs/block-residency-and-chaining.md#prefetching-the-next-single-block-projection-dropped) | Dropped: saved 1.57 s (1.5%), cost +72 MiB VRAM & staging |
| Early Dec | Chained FP32 VAE residual blocks | [Encoder & VAE](docs/encoder-and-vae.md#chained-fp32-vae-residual-blocks-dropped) | Dropped: saved 0.43 s in blocks / 0.63 s decode; kept separate |
| 2026-12-07 | Two, three, and four denoising steps (`eeb6a7e`) | [MX330 baseline](docs/mx330-baseline-and-setup.md#two-three-and-four-denoising-steps) | 3 steps -20.4% wall, 2 steps -41.3% wall at identical VRAM |
| 2026-12-07 | Four-step FLUX.2 GGUF comparison (`sd.cpp` Q6_K / Q4_K_M vs. Iris Lite INT8) | [Quantization](docs/quantization.md#four-step-flux2-gguf-comparison) | `sd.cpp` Q4_K_M 24.6% faster wall than pre-resident INT8, ~1.9× VRAM |
| 2026-12-08 | Fixed-precision VRAM controls (`f80b94e`: `sd.cpp` caps, INT8 cache, shared BF16) | [Quantization](docs/quantization.md#fixed-precision-vram-controls) | INT8 VRAM cache dropped (≤ 0.55 s); BF16 engines within 2.9 s; speed gain came from 4-bit |
| 2026-12-08 | Full-size 4-bit MLP projection microbenchmark (`6fd663a`) | [Quantization](docs/quantization.md#full-size-4-bit-mlp-projection-microbenchmark) | Direct `Q4_K` -10.4% time / -43.8% payload vs. INT8; unpack-to-INT8 dropped |
| 2026-12-08 | Chained INT8 single-block SwiGLU (`7ef15b5` / `496ff0b`) | [Block residency & chaining](docs/block-residency-and-chaining.md#chained-int8-single-block-swiglu) | Saved 4.05 s (6.3%) denoising at 599 MiB VRAM; now `IRIS_CUDA_SINGLE_BLOCK=0` fallback |
| 2026-12-08 | Within-block quantized single-block residency (`05ba58d` / `36889b0`) | [Block residency & chaining](docs/block-residency-and-chaining.md#quantized-int8--mixed-int8bf16-single-blocks-496ff0b--05ba58d--36889b0) | Saved 12.00 s (19.4%) denoising at 599 MiB peak VRAM |
| 2026-12-10 | `Q4_K` placement in within-block resident single blocks (`04d10ab`) | [Quantization](docs/quantization.md#q4_k-placement-in-within-block-resident-single-blocks) | Input-only `Q4_K` cut RSS by ~1.57 GiB & shaved 2.2–2.9 s denoising |
| 2026-12-10 | Within-block double-block residency (INT8 MLP `4fc922e`/`75b3eb8` & FP32 `ff8396a`) | [Block residency & chaining](docs/block-residency-and-chaining.md#within-block-activation-residency--double-blocks) | Saved 7.48 s (13.5%) INT8 denoising & 14.66 s (14.1%) FP32 denoising |
| 2026-12-11 | CUDA block profiling & across-block single-block chaining (`967c5e3` / `121821d` / `6d860d5` / `8bc094b`) | [Block residency & chaining](docs/block-residency-and-chaining.md#across-block-chaining--single-blocks--cuda-event-profiling) | Saved 3.90 s (8.4%) INT8 denoising & ~10 s FP32 single blocks across txt2img & edit routes |
