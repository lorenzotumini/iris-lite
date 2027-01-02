# Iris Lite low-memory roadmap and system map

Iris Lite aims to make local image generation practical on laptops and desktops with limited RAM or VRAM. This document is the live **system map, optimization coverage matrix, and roadmap**. Detailed measurements and test logs live by topic under `docs/`, and the chronological timeline lives in [BENCHMARKS.md](BENCHMARKS.md).

## Terminology & architecture

- **Within-block activation residency:** Keeping intermediate tensors on CUDA *inside* one block (returning hidden state to the host at block boundaries).
- **Across-block chaining:** Keeping hidden state and precomputed modulation on CUDA *across* consecutive blocks (`IRIS_CUDA_SINGLE_CHAIN`), avoiding per-block CPU AdaLN, gated residuals, and PCIe round-trips.
- **Weight caching / residency:** Retaining weights in VRAM across denoising steps (distinct from activation residency; dropped on 2 GiB VRAM — see [VRAM controls](docs/quantization.md#fixed-precision-vram-controls)).

Key files for the unified CUDA build (`make cuda` / `make cuda-portable`):
- [`iris_cuda_policy.h`](iris_cuda_policy.h): Pure routing policy (`auto`, `device`, `stream`, `hybrid`, `cpu`) and decoder-aware VRAM budget estimates.
- [`iris_cuda.cu`](iris_cuda.cu): Device backend (`SM 7.x` IEEE FP16 with FP32 accumulation; `SM 8.0+` BF16 + FlashAttention).
- [`iris_cuda_offload.cu`](iris_cuda_offload.cu): Hybrid offload backend (`SM 6.x` Pascal default, and fallback when even streamed device mode exceeds free VRAM).
- [`iris_transformer_flux.c`](iris_transformer_flux.c): `flux_forward_internal` routes txt2img and reference-image edits through the same FLUX.2 stages (`[text, target, references]`).

## Optimization coverage matrix

### Model × CUDA backend (unified `make cuda`)

| Capability | FLUX.2 (Quality / Fast / BF16) | Z-Image Turbo (6B) | FLUX.3 Image Klein | Notes |
|---|---|---|---|---|
| **SM 6.x hybrid offload** | Default (`auto`) | No | No | `iris_cuda_offload.cu` · [MX330 baseline](docs/mx330-baseline-and-setup.md) |
| **SM 7.x device IEEE FP16** | Default (`compute_75` verified) | Basic device path | Basic device path | Needs physical SM 7.5 timing · [Desktop CUDA](docs/desktop-cuda.md#sm-7x-volta--turing-fp16-device-backend) |
| **SM 8.0+ device BF16 + FlashAttention** | Default | Default | Default (synthetic tested) | [Desktop CUDA](docs/desktop-cuda.md) · [Integration](docs/historical-comparisons.md) |
| **Partial block residency** | Default | **Missing** (all-or-nothing) | **Missing** (all-or-nothing) | Next major parity item |
| **2-slot overlapped streaming** | Default | **Missing** | **Missing** | Next major parity item |
| **Decoder-aware reserve & TAEF2** | Default | Original VAE only | Original VAE only | Evicts encoder then transformer on OOM |

### FLUX.2 Klein 4B hybrid CUDA (`--cuda-mode hybrid`)

The editing column applies to ordinary Klein; Fast is text-to-image only and shares the same block schedules with a 48-row text path.

| Optimization / Stage | FP32 (BF16) | Compact / INT8 | Q4_K | txt2img | img2img / multi-ref | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Progressive resolution & step-2 finish | Optional | Optional (Quality) | — | Yes | Yes | [Presets](docs/mx330-baseline-and-setup.md#progressive-preset-integration) · [Finish choice](docs/mx330-baseline-and-setup.md#choosing-a-progressive-finish) |
| Single blocks — within-block residency | Default | Default | Scratch | Yes | Yes | [Log](docs/block-residency-and-chaining.md#within-block-activation-residency--single-blocks) |
| Single blocks — across-block chaining | Default | Default | [Scratch, in](docs/quantization.md#small-trial-with-q4_k-single-block-inputs) | Yes | Yes | `IRIS_CUDA_SINGLE_CHAIN=0` disables · [Log](docs/block-residency-and-chaining.md#across-block-chaining--single-blocks--cuda-event-profiling) |
| Single blocks — fused INT8 SwiGLU | N/A | Default | N/A | Yes | Yes | `IRIS_CUDA_SINGLE_BLOCK=0` selects CPU SwiGLU · [Log](docs/block-residency-and-chaining.md#chained-int8-single-block-swiglu) |
| Transposed BF16 single & double MLPs | Default (SM 6.0+, ≥768 rows) | — | — | Yes | Yes | `IRIS_CUDA_TRANSPOSED_BF16=0` disables · [Log](docs/block-residency-and-chaining.md#bf16-layout-integration) |
| Transposed INT8 fused input & output | — | Default (SM 6.0+, ≥512 tok) | — | Yes | Yes | [Input](docs/block-residency-and-chaining.md#transposed-int8-fused-input-weights) · [Output](docs/block-residency-and-chaining.md#transposed-int8-single-block-output-weights) |
| Transposed INT8 double-block MLPs | — | Default (SM 6.0+, ≥512 rows/stream) | — | Yes | Yes | `IRIS_CUDA_TRANSPOSED_DOUBLE_MLP=0` disables · [Log](docs/block-residency-and-chaining.md#transposed-int8-double-block-mlp-weights) |
| Overlapped INT8 uploads, transpose & panels | — | Default (transposed) | — | Yes | Yes | `IRIS_CUDA_OVERLAP_UPLOADS=0` / `IRIS_CUDA_INT8_PANELS=0` · [Log](docs/block-residency-and-chaining.md#int8-panel-integration) |
| Double blocks — within-block residency | Default | Default | No | Yes | Yes | Enabled when workspace fits · [Log](docs/block-residency-and-chaining.md#within-block-activation-residency--double-blocks) |
| Double blocks — across-block chaining | Scratch | Scratch | — | Scratch | Scratch (INT8) | Dropped (~0.24–0.44 s 4-step est.) · [Log](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks) |
| Double-to-single transition | Host handoff | Host handoff | — | Yes | Yes | Host concatenates text and image states |
| Mapped shared weights & tiled AdaLN | Default (mmap) | Default (mmap) | Untested | Yes | Yes | 512-row tiles · [Log](docs/block-residency-and-chaining.md#host-ram-during-denoising) |
| Tiled GPU attention & joint attention | Default | Default (FP32) | FP32 (scratch) | Yes | Yes | Packed Q/K + long-seq on SM 6.0+ (24 & 32 heads) · [Log](docs/block-residency-and-chaining.md#pascal-fp32-attention-tuning) |
| Transformer INT8 quantization (100 mats) | Baseline | Compact (Quality/Fast) | Scratch single-in | Yes | Yes | [Models](docs/models.md) · [Experiments](docs/quantization.md) |
| Qwen3 padding skip & mapped lookup | Default | Default | Same | Yes | Yes | [Log](docs/encoder-and-vae.md#mapped-token-lookup-and-packed-flux2-encoder) |
| Qwen3 INT8 weights (FP32 activations) | Optional | Compact (Quality/Fast) | Independent | Yes | Yes | [Log](docs/encoder-and-vae.md#int8-qwen3-weights) |
| Adaptive text length | Opt-in (`--text-context adaptive`) | Quality default (128/256/512) | — | Yes | Yes | Fast stays at 48 · [Log](docs/encoder-and-vae.md#portrait-and-multi-reference-coverage) |
| CLI exact embeddings (`-e`) | Supported | Supported | Scratch | Yes | — | [Log](docs/encoder-and-vae.md#qwen3-padding-skip-and-exact-embedding-reuse) |
| TAEF2 encode / decode | Auto if installed | Auto if installed | Same | Yes | Yes | `--encoder original` / `--decoder original` · [Log](docs/encoder-and-vae.md#taef2-integration) |
| Original VAE tiled 3×3 GPU convs | Fallback / explicit | Fallback / explicit | Same | Yes | Yes | Encode (stride 1 & 2) & decode; `IRIS_CUDA_VAE=0` · [Log](docs/encoder-and-vae.md#tiled-fp32-original-vae-encode) |
| Shared 3×3 neighborhood packing | Default | Default | Independent | Yes | Yes | x2plus, TAEF2, original VAE · `make test-cuda-conv` · [Log](docs/mx330-baseline-and-setup.md#packing-3x3-neighborhoods-on-cuda) |
| Clean predicted previews & ref cache | Optional | Quality optional | — | Yes | Yes | Interactive ref cache (4 entries, 8 MiB) · [Log](docs/encoder-and-vae.md#prediction-integration) |
| Host RAM release during final decode | Default | Default | Untested | Yes | Yes | [Mapped page release](docs/encoder-and-vae.md#host-ram-during-final-decode) and [4 MiB CPU 3×3 tiles](docs/encoder-and-vae.md#shared-cpu-convolution-integration) |

## Current baseline snapshot (512×512, compact INT8, TAEF2)

The laptop rows show single-process runs with fresh prompts and PNG output. The desktop rows give first and repeat medians within a process, excluding PNG output. Use these as examples of shipped paths. Host load and file caching affected the laptop timings.

| Hardware | Build / automatic mode | Quality (4 steps) | Fast (1 step) | Peak RSS | Peak VRAM | Details |
|---|---|---:|---:|---:|---:|---|
| **i7-1065G7** (WSL2, automatic threads) | CPU AVX-512 VNNI | — | 14.28 s | 4.41 GiB | — | [Fast](docs/mx330-baseline-and-setup.md#automatic-cpu-threading-integration) |
| **i7-1065G7** (WSL2, 4 BLAS threads) | CPU AVX-512 VNNI | 73.87 s (earlier build) | 15.15 s | 4.40–4.58 GiB | — | [Quality](docs/encoder-and-vae.md#cpu-vnni-integration) · [Fast](docs/encoder-and-vae.md#shared-cpu-convolution-integration) |
| **i7-1065G7** (WSL2, 4 BLAS threads) | CPU OpenBLAS (FP32 fallback) | 191.23 s | 62.09–67.14 s | 4.54–4.58 GiB | — | [Quality](docs/mx330-baseline-and-setup.md#four-step-quality-on-the-laptop-cpu) · [Fast](docs/mx330-baseline-and-setup.md#avx-512-vnni-projections) |
| **MX330 2 GiB** (WSL2, 4 BLAS threads) | Hybrid (FP32/INT8) | 31.87 s | 10.46 s | 4.16 GiB | 345–363 MiB | [Unified CUDA](docs/mx330-baseline-and-setup.md#unified-cuda-on-the-mx330) |
| **RTX 3070 Ti 8 GiB** (Linux) | Device BF16 (resident) | 2.43 / 1.57 s (1st/rpt) | 1.73 / 0.83 s | ~4.80 GiB | ~4.55–4.57 GiB | [Desktop CUDA](docs/desktop-cuda.md#compact-models-on-desktop-cuda) |
| **RTX 5060 Ti 16 GiB** (Linux) | Device BF16 (resident) | 2.29 / 1.41 s (1st/rpt) | 1.64 / 0.73 s | ~4.80 GiB | ~7.11–7.13 GiB | [Desktop CUDA](docs/desktop-cuda.md#compact-models-on-desktop-cuda) |

### Bottlenecks & remaining limits

| Target | Primary speed limit | Primary memory / usability limit | Where time goes (512×512, compact INT8, TAEF2) |
| --- | --- | --- | --- |
| **CPU-only** (i7-1065G7) | Single-block projections and attention | Host RAM. INT8 reuses the FP32 tile workspace. [Tiled attention](docs/mx330-baseline-and-setup.md#tiled-cpu-attention) bounds score storage per worker. | Single blocks took 80% of Quality denoising in the [double-block integration check](docs/mx330-baseline-and-setup.md#double-block-vnni-integration). |
| **MX330 2 GiB** (hybrid CUDA, WSL2) | Matrix multiplication and tiled FP32 attention | Mapped weights contribute to peak RSS. Larger images and [multiple references](docs/encoder-and-vae.md#portrait-and-multi-reference-coverage) need more VRAM. | Chaining and overlapped INT8 uploads reduce transfer overhead. [Block profiles](docs/block-residency-and-chaining.md) |
| **Desktop CUDA 8–16 GiB** (device BF16) | **Resident: launch/decode overhead & GPU compute** (repeat 512×512 runs take 0.73–1.57 s). **Constrained/streaming: PCIe weight uploads** when blocks don't fit in VRAM | **VRAM** — full resident compact INT8 uses ~4.55–4.57 GiB on 8 GiB and ~7.11–7.13 GiB on 16 GiB; Z-Image 6B and FLUX.3 still lack partial residency / 2-slot streaming | First run pays upload + CUDA/workspace setup (~0.9 s above repeat on both 3070 Ti and 5060 Ti). Under tight VRAM, decoder-aware reserves and OOM eviction retries keep runs alive. |

## Status

### Done (shipped)

- **Compact INT8 models** ([recipes](docs/models.md)): **Iris Lite Quality** (6.87 GiB, 4-step distilled Klein 4B) and **Iris Lite Fast** (6.87 GiB standalone, +3.79 GiB hard-linked, 1-step EPFL VITA RDM), with 100 INT8 transformer projections and 27-layer INT8 Qwen3.
- **Unified CUDA binary** (`make cuda`, `make cuda-portable`): Runtime selection across `auto`/`device`/`stream`/`hybrid`/`cpu`, retiring the hybrid-only build. Validated on RTX 3070 Ti, RTX 5060 Ti, and physical 2 GiB MX330. [Desktop CUDA](docs/desktop-cuda.md#unified-cuda-selection) · [MX330](docs/mx330-baseline-and-setup.md#unified-cuda-on-the-mx330)
- **SM 7.x IEEE FP16 device backend:** In-place BF16→FP16 conversion and direct INT8→FP16 expansion with FP32 accumulation (verified via `compute_75` PTX). [Details](docs/desktop-cuda.md#sm-7x-volta--turing-fp16-device-backend)
- **Hybrid SM 6.0+ compute & memory pipeline:** Within-block double residency, across-block single chaining, transposed INT8/BF16 weights with overlapped panels, fused INT8 SwiGLU, long-sequence packed Q/K attention (24 & 32 heads), adaptive workspace up to 1,536 MiB, and shared 9-tap 3×3 CUDA convs. [Block log](docs/block-residency-and-chaining.md)
- **Device streaming & prompt reuse:** Partial block residency with 2-slot overlapped uploads, vectorized INT8 expansion, decoder-aware reserves, Qwen3 retention when memory permits, and OOM retry evictions. [Details](docs/desktop-cuda.md#cuda-streaming-and-prompt-reuse)
- **Conditioning, decoder & host RAM:** Qwen3 padding skip, mapped token lookup, adaptive Quality text context (128/256/512), exact `-e` embeddings, TAEF2 default encode/decode with strips, CUDA original VAE encode/decode, interactive reference caching, and `MADV_DONTNEED` host page release. [Encoder & VAE](docs/encoder-and-vae.md)
- **Sampling & upscaling UX:** Clean predicted previews, 3-step Quality presets, progressive resolution (`Balanced` / `Refined`) with optional step-2 finish choice, and `x2plus` / Lanczos 2× upscaling. [README](README.md#progressive-resolution)

### Dropped or superseded

- **Reusing block corrections across steps:** Three full steps were faster, closer to the original, and used less VRAM. [Log](docs/block-residency-and-chaining.md#reusing-block-corrections-across-steps)
- **Selective block skipping:** Distorted portraits and lettering at ~3-step runtime; use `--steps 3` instead. [Log](docs/block-residency-and-chaining.md#selective-block-skipping)
- **Across-block double-block chaining:** Only ~0.24–0.44 s estimated over 4 steps. [Log](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks)
- **Mixed Q5_K / Q6_K MLPs:** Splitting single-block inputs cost ~3.85 s; fused alternative had no clear speed gain and worse geometry. [Log](docs/quantization.md#calibrated-q5_k-and-q6_k-mlp-weights)
- **VRAM weight caching across steps (BF16 / INT8):** Skipped ~2.5 GiB uploads for ≤0.55 s gain at +504–878 MiB VRAM. [Log](docs/quantization.md#fixed-precision-vram-controls)
- **Double-buffered host staging & next-projection prefetch:** Negligible end-to-end gains vs. complexity/memory cost. [Staging](docs/mx330-baseline-and-setup.md#double-buffered-weight-upload-dropped) · [Prefetch](docs/block-residency-and-chaining.md#prefetching-the-next-single-block-projection-dropped)
- **Partial chaining (FP32 double MLPs, Qwen3 MLPs, VAE residual blocks) & 4-bit unpack-to-INT8:** Superseded or worse than direct/separate paths. [Double MLPs](docs/block-residency-and-chaining.md#dropped-and-superseded-transformer-trials) · [Qwen3/VAE](docs/encoder-and-vae.md#chained-fp32-vae-residual-blocks-dropped) · [Unpack](docs/quantization.md#full-size-4-bit-mlp-projection-microbenchmark)
- **Legacy INT8 sidecars (`IRIS_CUDA_INT8_WEIGHTS`):** Kept for compatibility only; compact checkpoints are the supported path. [Recipes](docs/quantization.md#historical-intermediate-recipes-and-legacy-sidecars)

### Validation verdicts

- **Upscaling & Fast resolution:** Keep current `x2plus` overlap (max 1/255 diff at tile joins) and keep Fast default at 512×512 (`384` lost separation, `768` kept geometry errors). `GFPGAN` remains experimental. [Logs](docs/mx330-baseline-and-setup.md#checking-x2plus-tile-joins)
- **Reference sizing & high-res presets:** Keep standard 720 reference limit (full 1024 nearly doubled runtime). On rectangular 1024×768, `Refined` repaired lettering vs. `Balanced` while saving ~20 s over `Native`. [Ref](docs/mx330-baseline-and-setup.md#station-lettering-at-step-two) · [Presets](docs/mx330-baseline-and-setup.md#rectangular-1024768-preset-comparison)
- **TAEF2:** Use by default when installed. Both CUDA modes can accelerate it. [CPU measurements](docs/encoder-and-vae.md#taef2-on-cpu-openblas) · [Device CUDA](docs/desktop-cuda.md#compact-models-on-desktop-cuda) · [Hybrid CUDA](docs/mx330-baseline-and-setup.md#unified-cuda-on-the-mx330)

## Roadmap

### Next

1. **Port partial residency & 2-slot streaming to Z-Image 6B and FLUX.3:** Replace all-or-nothing `iris_dev_weights_fit()` in `iris_transformer_zimage.c` and `iris_transformer_flux3.c` using the FLUX.2 budget and `iris_dev_stage_*` overlap pattern.
2. **Desktop GUI integration:** Expose the [progressive finish choice](README.md#choose-a-finish-after-the-preview) and clean predicted previews, keep cached prompt embeddings separate for Quality and Fast, add a mid-generation cancel hook, and serialize inference on one worker thread (progress callbacks and `iris_get_error()` are process-global).
3. **Portable CPU inference.** Extend the [CPU projection kernels](#portable-cpu-inference) to more x86 and Arm processors.
4. **Broaden hardware validation.** Benchmark physical `SM 7.5` (Turing) and 4 GiB GPUs. Check CPU fallback and hybrid execution on those systems separately from CPU-only threading. Evaluate integrated GPUs with Vulkan or OpenVINO and investigate NPU support where available. Validate ROCm, Metal and full-checkpoint FLUX.3 as hardware and weights become available.

### Portable CPU inference

**Shipped.** Quality and Fast share the [CPU INT8 kernels](iris_cpu_int8.c) for [Qwen3](docs/encoder-and-vae.md#cpu-vnni-integration), [single-block projections](docs/mx330-baseline-and-setup.md#cpu-int8-integration) and [double-block projections](docs/mx330-baseline-and-setup.md#double-block-vnni-integration). Supported x86-64 OpenBLAS builds prefer AVX-512 VNNI, then [AVX2 with FMA](docs/mx330-baseline-and-setup.md#avx2-cpu-projections). Both temporarily quantize activations in groups of 64, which can change the image. `make blas-portable` keeps a conservative baseline. Unsupported CPUs, shapes and workspace limits use the [FP32 fallback](iris_kernels.c), also selectable with `IRIS_CPU_INT8=0`. [oneDNN comparison](docs/mx330-baseline-and-setup.md#onednn-and-custom-vnni-projections)

The [VNNI kernel](docs/mx330-baseline-and-setup.md#vnni-cache-reuse-and-loop-unrolling) unrolls all 16 dot-product iterations per group, keeping the same activation and weight layouts. FLUX.2 [BLAS attention](docs/mx330-baseline-and-setup.md#tiled-cpu-attention) shares one tiled implementation across both block types, generation and editing, and compact and original checkpoints.

TAEF2, the original VAE and x2plus share [tiled CPU convolution](docs/encoder-and-vae.md#shared-cpu-convolution-integration). The BLAS path targets 4 MiB per 3×3 tile and copies contiguous rows for stride one with one pixel of padding.

The Linux OpenBLAS CLI uses [automatic threading](README.md#automatic-cpu-threading) whenever FLUX.2 runs entirely on CPU, including [CUDA builds in CPU mode](docs/mx330-baseline-and-setup.md#automatic-threading-in-the-cuda-cli). INT8 projections use logical CPUs, while general BLAS and attention workers use physical cores. Concurrent attention workers each use a single BLAS thread. [Integration checks](docs/mx330-baseline-and-setup.md#automatic-cpu-threading-integration)

**Next.** Repeat the [automatic versus manual comparison](docs/mx330-baseline-and-setup.md#low-load-vnni-repeat) on other CPUs, including a desktop with more cores. Check both Quality and Fast.

**Portability.** Validate AVX2 on a physical AVX2-only processor. Evaluate 256-bit AVX-VNNI and Arm NEON dot products independently. Share activation quantization, scratch management and threading. Isolate packing and dot products behind runtime checks. Require a measured benefit over local BLAS before enabling each path.

### Research backlog

- **Native sampling in the GUI.** Consider [pausing after a prediction](docs/encoder-and-vae.md#predicted-previews-during-four-step-quality-sampling) and continuing at the same resolution without repeating a step.
- **Saved previews.** Retain [predicted latents](docs/encoder-and-vae.md#prediction-integration) so users can decode and save an earlier result on demand.
- **Small final images.** Compare generating at 384×384 and upscaling the finished image to 512×512 with native three-step Quality. The [progressive trial](docs/mx330-baseline-and-setup.md#progressive-resolution-with-quality) resized latents during sampling.
- **Distilled text encoder.** Investigate a smaller encoder that reproduces the three Qwen3 hidden states used for 7,680-wide Klein 4B conditioning.
- **Hybrid prompt encoding.** Check [CPU VNNI with CUDA denoising](docs/encoder-and-vae.md#cpu-qwen3-with-hybrid-cuda-denoising) on more CPU/GPU combinations and Quality images before choosing an automatic policy.
- **Alternative sampling:** Expand [3-step preset validation](docs/mx330-baseline-and-setup.md#three-step-schedules-for-previews-and-finished-images) to more faces, text, and edits.
- **Smaller decoders / encoders:** Compare [FLUX.2 small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) against TAEF2 on saved latents if textures/lettering need more fidelity.
- **Offload cutoffs & iGPU:** Profile smaller projections separately; treat Intel Iris Plus / DirectML as a separate backend investigation.

### Deferred

- **Iris Lite Small & further quantization:** Revisit `Q4_K` (input-only trial reached 6.18 GiB disk / 3.79 GiB RSS) if a concrete low-RAM target justifies testing outputs in shared workspace across more seeds. [Log](docs/quantization.md#small-trial-with-q4_k-single-block-inputs)
- **Example gallery:** Side-by-side Fast, 2-step Quality, and 4-step Quality examples with prompt, seed, resolution, decoder, and time.

## Topic documentation index

- [Model recipes, shared installation, and release checklist](docs/models.md)
- [Desktop CUDA benchmarks and unified selection](docs/desktop-cuda.md)
- [MX330 baseline, hardware setup, upscaling, and progressive sampling](docs/mx330-baseline-and-setup.md)
- [Transformer attention, within-block residency, and across-block chaining](docs/block-residency-and-chaining.md)
- [Quantization experiments, GGUF comparisons, Q4_K, and VRAM controls](docs/quantization.md)
- [Text encoding, reference images, and VAE decoding](docs/encoder-and-vae.md)
- [Integration results (8 GiB / 16 GiB) and historical upstream comparisons](docs/historical-comparisons.md) · [Historical Apple Silicon log](SPEED.md)
- [Chronological experiment index](BENCHMARKS.md)

## Validation guidelines

- For laptop speed comparisons, warm the model cache, alternate baseline and candidate runs, record GPU clocks/temperatures, Windows CPU/RAM activity, and WSL swap I/O, and use CUDA events for kernel timings. Repeat pairs with host stalls before drawing wall-time conclusions.
- Use the smallest check that measures the change: for lossless encoder work, compare exported FP32 embeddings byte for byte; reserve full image comparisons for changes affecting output quality or end-to-end metrics.
