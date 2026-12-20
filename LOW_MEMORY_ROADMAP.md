# Iris Lite low-memory roadmap and system map

Iris Lite aims to make local image generation practical on laptops and
desktops with limited RAM or VRAM. This document tracks **what is done,
what is experimental or dropped, and what is planned next**, plus the
current system map. For detailed experiment logs by topic, see `docs/`;
for the chronological timeline, see [BENCHMARKS.md](BENCHMARKS.md).

## Status overview

### Done (shipped)

- **Compact INT8 models ([recipes and releases](docs/models.md)):**
  - **Iris Lite Quality v1** (6.87 GiB): 4-step distilled FLUX.2 Klein 4B with INT8 Qwen3 (27 layers), 100 INT8 transformer projections (including double-block attention), original tokenizer and VAE. Text-to-image, editing, and multi-reference.
  - **Iris Lite Fast v1** (6.87 GiB standalone, **+3.79 GiB** hard-linked alongside Quality): 1-step EPFL VITA RDM transformer with the same INT8 recipe, 512×512 default, 48 text positions. Text-to-image only.
- **Hybrid CUDA execution (`make cuda-offload`, FLUX.2 Klein 4B):**
  - Within-block residency for double blocks and across-block chaining for single blocks (`IRIS_CUDA_SINGLE_CHAIN`) across txt2img, img2img, and multi-ref.
  - Fused INT8 SwiGLU epilogue and transposed INT8 weights on Pascal SM 6.1 (≥512 tokens) for both single-block projections.
  - Tiled GPU attention and joint attention with head-major Q/K packing and long-sequence tuning on SM 6.1.
  - Shared forward pass (`flux_forward_internal`) and unified single-block runner (`iris_cuda_offload_single_block`).
- **Text encoder and decoder:**
  - Qwen3 padding skip (saved 2.0–2.8 s), mapped token lookup (encoding RSS 7.93 → 5.79 GiB), INT8 Qwen3 weights with FP32 activations (encoding RSS 5.76 → 3.21 GiB), and exact FP32 embedding export/reuse (`-e` / `--save-embeddings`).
  - Automatic **TAEF2** decoder selection (`--decoder auto`, falling back to the original VAE; ~10 s faster decode and lower VRAM peak at 512×512). Original VAE keeps tiled 3×3 GPU convolutions (`IRIS_CUDA_VAE=0` disables GPU decode).
- **Host RAM reductions:**
  - Transformer page release after sampling (`madvise(MADV_DONTNEED)` on Linux), one-pass VAE scratch, and 32 MiB RGB convolution tiles (peak RSS 7.36 → 5.46 GiB).
  - Mapped shared transformer weights and 512-row tiled FP32 modulation (4-step 512×512 peak RSS 5.46 → **4.47 GiB** saved embedding, **4.50 GiB** fresh prompt; **~4.2 GiB** with TAEF2).
- **Device CUDA backend (`make cuda`):**
  - Free-VRAM checks before loading weights, layer/block streaming when residency would leave <2 GiB free, direct BF16 uploads, and OOM retry for GPU VAE decode after releasing the transformer.

### In progress / experimental (scratch, not default)

- **Iris Lite Small (`Q4_K` single-block inputs):** Reduced model size from 6.87 → 6.18 GiB and saved-embedding peak RSS from 4.48 → 3.79 GiB while keeping 599 MiB overall VRAM peak. **Open:** clean idle-laptop speed comparison and multi-seed preview quality checks; testing `Q4_K` single-block outputs in the shared workspace. Further [estimates down to 4.93 GiB](docs/quantization.md#iris-lite-small-size-estimates) are untested. [Trial log](docs/quantization.md#small-trial-with-q4_k-single-block-inputs)
- **Across-block chaining for double blocks:** Scratch build saved ~0.24 s (FP32) and ~0.44 s (INT8) over 4 steps on MX330. Kept per-block schedule for now. [Log](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks)
- **Mixed Q5_K / Q6_K MLP precision:** Splitting single-block inputs cost ~3.85 s over 4 steps; keeping single-block inputs fused INT8 with Q5_K double MLPs + Q6_K Qwen3 reached ~6.48 GiB estimated size with no clear wall-time win and geometry regressions on one seed. Releasing the extra Q6_K mapping cut RSS to 7.21 GiB in one check. [Calibration](docs/quantization.md#calibrated-q5_k-and-q6_k-mlp-weights) · [Combined runs](docs/quantization.md#fused-int8-single-blocks-with-q5_k-double-blocks-and-q6_k-qwen3)

### Dropped or superseded

- **VRAM weight caching across steps (BF16 / INT8):** Retaining up to 847 MiB skipped ~2.5 GiB of uploads but added no gain in BF16 and ≤0.55 s in INT8 at +504–878 MiB VRAM. [VRAM controls](docs/quantization.md#fixed-precision-vram-controls)
- **Double-buffered weight upload:** Saved 2.54 s in two projections, swamped by end-to-end variance. [Log](docs/mx330-baseline-and-setup.md#double-buffered-weight-upload-dropped)
- **Prefetching next single-block projection (2nd stream):** Saved 1.57 s (1.5%) at +72 MiB VRAM and +72 MiB pinned staging. [Log](docs/block-residency-and-chaining.md#prefetching-the-next-single-block-projection-dropped)
- **Chained FP32 double-block MLPs:** Superseded by full within-block double-block residency. [Log](docs/block-residency-and-chaining.md#dropped-and-superseded-transformer-trials)
- **Chained FP32 VAE residual blocks:** Saved only 0.43 s in blocks / 0.63 s full decode. [Log](docs/encoder-and-vae.md#chained-fp32-vae-residual-blocks-dropped)
- **Qwen3 MLP chaining:** Estimated ~0.64 s saving while requiring GPU SwiGLU. [Log](docs/encoder-and-vae.md#qwen3-projection-profile-mlp-chaining-dropped)
- **4-bit unpack-to-INT8 on device:** Slower, higher VRAM, and ~3× worse SwiGLU L2 error than direct `Q4_K`. [Microbenchmark](docs/quantization.md#full-size-4-bit-mlp-projection-microbenchmark)
- **Legacy INT8 sidecars (`IRIS_CUDA_INT8_WEIGHTS`):** Retained in code for compatibility while standalone compact checkpoints (Quality v1 / Fast v1) are the supported path. [Historical recipes](docs/quantization.md#historical-intermediate-recipes-and-legacy-sidecars)

## Planned work

### Hybrid CUDA and CPU (laptop target)

- **Transposed INT8 double-block MLPs:** Benchmark including streamed transpose cost (both single-block projections already use transposed INT8 at eligible shapes).
- **Direct `Q4_K` in the shared workspace:** Test single-block outputs alongside inputs; rerun idle-laptop timing pairs; evaluate 2- and 3-step Small previews vs. 4-step Quality across more seeds (and consider showing a predicted clean latent mid-run).
- **Offload cutoffs:** Profile smaller projections separately, including Intel Iris Plus / DirectML.
- **Investigate WSL timing gaps:** Diagnose the recurring ~3 s sampling gaps before attributing small speed differences to kernel changes.

### Discrete GPU (`make cuda`)

- **Partial weight retention budgets:** Compare keeping select weights resident alongside streamed blocks (leaving room for activations, workspace, and VAE decode) instead of all-or-nothing residency.
- **Upload prefetch & profiling:** Profile weight uploads before overlapping next-block transfers on a second stream (weigh host RAM cost).
- **VAE memory at higher resolutions:** Shrink VAE workspace to reduce transformer eviction/reload on OOM retries; measure fresh-process vs. in-process repeats.
- **4 GiB GPU testing:** Compare streaming vs. full residency of quantized FLUX.2 Klein 4B when hardware is available.

### Faster modes (may change image output)

| Technique | Idea and tradeoff |
| --- | --- |
| **Expand or mix quantization** | Keep sensitive matrices higher precision while compressing large MLPs/encoders to INT8 or `Q4_K`. Compare details, speed, VRAM, and RSS. |
| **Fewer denoising steps** | 3 steps saved 20.4% wall time and 2 steps saved 41.3% (pre-chaining expanded INT8) at identical VRAM. Test alternate grids and editing across more seeds. |
| **Generate smaller and upscale** | Render at 384×384 and upscale to 512×512 to cut transformer and VAE cost. |
| **Reuse denoiser results** | Evaluate Cache-DiT-style reuse separately for 4-step Klein vs. simply running fewer steps. |
| **Shorter text conditioning (Quality)** | Compare 512, 256, 128, and 48 rows on Quality (truncating saved FP32 embeddings first) before changing Qwen3 encoding or cache compatibility. |
| **Selective block skipping** | Skip individual blocks at chosen timesteps and compare against fewer steps at matched runtime. |

### Smaller models and distillation

1. **TAEF2 coverage:** Test larger resolutions, intermediate predictions, repeated edits, GPU acceleration outside `make cuda-offload`, and smaller activation buffers when workspace limits force CPU fallback.
2. **Fast v1 breadth:** Broaden 384×384 and 768×768 checks before recommending those sizes; hands and object geometry remain unreliable.
3. **TAEF2 encoder for edits:** Measure input encoding cost and reference fidelity after one and repeated edits (decoder checks alone do not validate editing).
4. **Intermediate decoder:** If TAEF2 softens important texture/lettering, benchmark [Black Forest Labs' small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) on saved latents.
5. **Smaller text encoder:** Investigate distilling Qwen3's three extracted hidden states into a smaller network matching the 7,680-wide conditioning tensor.

### Platform validation

- Full-checkpoint **FLUX.3** inference validation.
- Runtime testing of **Metal (`make mps`)** and **ROCm (`make rocm`)** in this fork, recording model, memory budget, and fallback behavior.

## Current MX330 baseline snapshot

End-to-end 512×512, 4 OpenBLAS threads, GeForce MX330 (2 GiB VRAM, WSL2).
Compact runs use TAEF2; pre-compact runs use the original VAE.

| Model / configuration | Steps | Fresh wall time | Peak RSS | Sampled peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Fast v1 (compact INT8 RDM) | 1 | 11.24 s (median, 4 prompts) | ~4.15–4.16 GiB | 345 MiB |
| Quality v1 (compact INT8) | 2 | 25.49 s (median, 4 prompts) | ~4.19 GiB | 439 MiB |
| Quality v1 (compact INT8) | 4 | 42.74 s (portrait repeat) | ~4.19 GiB (4.50 GiB orig. VAE) | 439 MiB (599 MiB orig. VAE) |
| Expanded INT8 (pre-compact, orig. VAE) | 4 | 67.66 s (2-run avg) | 7.93 GiB | 599 MiB |
| BF16 / FP32 (pre-compact, orig. VAE) | 4 | 119.23 s (2-run avg) | 10.63 GiB | 603 MiB |

Remaining limits on the MX330:
- **GPU compute** is the main speed limit (earlier profiles measured ~24 s of GEMMs before layout tuning and 7.82 s of tiled attention before Q/K packing).
- **Host RAM / disk I/O** is the main usability limit on low-RAM laptops; denoising now sets peak RSS (~4.2–4.5 GiB with compact INT8, excluding OS and GPU memory).
- **VRAM (2 GiB)** is comfortably bounded at 512×512 (345–439 MiB with TAEF2, 599 MiB with original VAE). Larger images and multi-ref edits raise workspace requirements.

## System map and terminology

- **Within-block activation residency:** Keeping intermediate tensors on CUDA *inside* a single block execution (returning hidden state to host at block boundaries).
- **Across-block chaining:** Keeping the hidden state and precomputed modulation on CUDA *across* consecutive blocks (`IRIS_CUDA_SINGLE_CHAIN`), avoiding per-block CPU AdaLN, gated residuals, and PCIe round-trips.
- **Weight caching / residency:** Retaining weight matrices in VRAM across denoising steps (distinct from activation residency; dropped on 2 GiB VRAM).

Key hybrid files:
- [`iris_transformer_flux.c`](iris_transformer_flux.c): `flux_forward_internal` routes txt2img and reference-image generation through the same FLUX.2 stages (`[text, target, references]`).
- [`iris_cuda_offload.cu`](iris_cuda_offload.cu): `iris_cuda_offload_single_block` shares a workspace and scheduler across precision variants; `project_int8_device` and `device_attention` serve eligible hybrid operations.

### Optimization coverage matrix (FLUX.2 Klein 4B, `make cuda-offload`)

The editing column applies to ordinary Klein; Fast v1 is text-to-image only
and shares the same block schedules with a 48-row text path.

| Optimization / Stage | FP32 (BF16) | Compact / INT8 | Q4_K | txt2img | img2img / multi-ref | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Single blocks — within-block residency | Default | Default | Scratch | Yes | Yes | [Log](docs/block-residency-and-chaining.md#within-block-activation-residency--single-blocks) |
| Single blocks — across-block chaining | Default | Default | Untested | Yes | Yes | `IRIS_CUDA_SINGLE_CHAIN=0` disables · [Log](docs/block-residency-and-chaining.md#across-block-chaining--single-blocks--cuda-event-profiling) |
| Single blocks — fused INT8 SwiGLU | N/A | Default | N/A | Yes | Yes | `IRIS_CUDA_SINGLE_BLOCK=0` selects CPU SwiGLU · [Log](docs/block-residency-and-chaining.md#chained-int8-single-block-swiglu) |
| Transposed INT8 fused input & output | — | Default (SM 6.1, ≥512 tok) | — | Yes | Yes | [Input](docs/block-residency-and-chaining.md#transposed-int8-fused-input-weights) · [Output](docs/block-residency-and-chaining.md#transposed-int8-single-block-output-weights) |
| Double blocks — within-block residency | Default | Default | No | Yes | Yes | Enabled when workspace fits · [Log](docs/block-residency-and-chaining.md#within-block-activation-residency--double-blocks) |
| Double blocks — across-block chaining | Scratch | Scratch | — | Scratch | Scratch (INT8) | ~0.24–0.44 s 4-step est. · [Log](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks) |
| Double-to-single transition | Host handoff | Host handoff | — | Yes | Yes | Host concatenates text and image states |
| Mapped shared weights & tiled AdaLN | Default (mmap) | Default (mmap) | Untested | Yes | Yes | 512-row tiles · [Log](docs/block-residency-and-chaining.md#host-ram-during-denoising) |
| Tiled GPU attention & joint attention | Default | Default (FP32) | FP32 (scratch) | Yes | Yes | Packed Q/K + long-seq on SM 6.1 · [Log](docs/block-residency-and-chaining.md#pascal-fp32-attention-tuning) |
| Transformer INT8 quantization (100 mats) | Baseline | Compact (Quality/Fast) | Scratch single-in | Yes | Yes | [Quality/Fast](docs/models.md) · [Experiments](docs/quantization.md) |
| Qwen3 padding skip & mapped lookup | Default | Default | Same | Yes | Yes | [Log](docs/encoder-and-vae.md#mapped-token-lookup-and-packed-flux2-encoder) |
| Qwen3 INT8 weights (FP32 activations) | Optional | Compact (Quality/Fast) | Independent | Yes | Yes | [Log](docs/encoder-and-vae.md#int8-qwen3-weights) |
| CLI exact embeddings (`-e`) | Supported | Supported | Scratch | Yes | — | [Log](docs/encoder-and-vae.md#qwen3-padding-skip-and-exact-embedding-reuse) |
| TAEF2 output decoder | Auto if installed | Auto if installed | Same | Yes | Yes | Edits still use original encoder · [Log](docs/encoder-and-vae.md#taef2-integration) |
| Original VAE tiled 3×3 GPU convs | Fallback / explicit | Fallback / explicit | Same | Yes | Yes | `--decoder original`, `IRIS_CUDA_VAE=0` · [Log](docs/encoder-and-vae.md#tiled-fp32-vae-decode) |
| Host RAM release during final decode | Default | Default | Untested | Yes | Yes | `MADV_DONTNEED` + 32 MiB RGB tiles · [Log](docs/encoder-and-vae.md#host-ram-during-final-decode) |

## Topic documentation index

- [Model recipes, shared installation, and release checklist](docs/models.md)
- [MX330 baseline, hardware setup, and step-count scaling](docs/mx330-baseline-and-setup.md)
- [Transformer attention, within-block residency, and across-block chaining](docs/block-residency-and-chaining.md)
- [Quantization experiments, GGUF comparisons, Q4_K, and historical recipes](docs/quantization.md)
- [Text encoder (Qwen3) and VAE / TAEF2 decoder optimizations](docs/encoder-and-vae.md)
- [Integration results (8 GiB / 16 GiB) and historical upstream comparisons](docs/historical-comparisons.md) · [Historical Apple Silicon log](SPEED.md)
- [Chronological experiment index](BENCHMARKS.md)

## Validation guidelines

- For laptop speed comparisons, warm the model cache, alternate baseline and candidate runs, record GPU clocks/temperatures, Windows CPU/RAM activity, and WSL swap I/O, and use CUDA events for kernel timings. Repeat pairs with host stalls before drawing wall-time conclusions.
- Use the smallest check that measures the change: for lossless encoder work, compare exported FP32 embeddings byte for byte; reserve full image comparisons for changes affecting output quality or end-to-end metrics.
