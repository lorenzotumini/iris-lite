# Iris Lite low-memory roadmap and system map

Iris Lite aims to make local image generation practical on laptops and
desktops with limited RAM or VRAM. This document tracks **what is done,
what is experimental or dropped, and what is planned next**, plus the
current system map. For detailed experiment logs by topic, see `docs/`;
for the chronological timeline, see [BENCHMARKS.md](BENCHMARKS.md).

## Status overview

### Done (shipped)

- **Compact INT8 models ([recipes and releases](docs/models.md)):**
  - **Iris Lite Quality** (6.87 GiB): 4-step distilled FLUX.2 Klein 4B with INT8 Qwen3 (27 layers), 100 INT8 transformer projections (including double-block attention), original tokenizer and VAE. Text-to-image, editing, and multi-reference.
  - **Iris Lite Fast** (6.87 GiB standalone, **+3.79 GiB** hard-linked alongside Quality): 1-step EPFL VITA RDM transformer with the same INT8 recipe, 512×512 default, 48 text positions. Text-to-image only.
- **[Automatic CUDA selection](#unified-cuda-selection) (`make cuda`).** The same binary supports resident and streamed device execution, hybrid offload and CPU fallback. Use `--cuda-mode` to override the default and `-v` to check the actual path for each stage.
- **Hybrid CUDA execution (`--cuda-mode hybrid`, FLUX.2 Klein 4B):**
  - Within-block residency for double blocks and across-block chaining for single blocks (`IRIS_CUDA_SINGLE_CHAIN`) across txt2img, img2img, and multi-ref.
  - Both BF16 single-block projections and resident BF16 double-block MLPs transpose weights during FP32 conversion on SM 6.0+ at 768 or more rows. They reuse the existing workspace.
  - Fused INT8 SwiGLU epilogue and transposed INT8 weights on SM 6.0+ for both single-block projections and the double-block MLPs. Transposition starts at 512 rows, counted separately for each double-block stream.
  - Overlapped uploads, transposes and matrix multiplication for those INT8 projections. Each group of output channels uses the existing pinned and device buffers.
  - Tiled GPU attention and joint attention with head-major Q/K packing and long-sequence tuning on SM 6.0+ (both 24-head 4B and 32-head 9B) [through 9,728 tokens](docs/block-residency-and-chaining.md#larger-images-and-integration), including text and references.
  - [Adaptive workspace](docs/block-residency-and-chaining.md#adaptive-workspace-and-smaller-projection-buffers) up to 1,536 MiB, with smaller INT8 projection buffers and [TAEF2 encode/decode strips](docs/encoder-and-vae.md#taef2-decoding-in-strips). Fast completed native 1536×1536 with saved text in 83.42 s at 1,459 MiB sampled VRAM.
  - Shared forward pass (`flux_forward_internal`) and unified single-block runner (`iris_cuda_offload_single_block`).
  - [Shared 3×3 convolution](docs/mx330-baseline-and-setup.md#packing-3x3-neighborhoods-on-cuda) for x2plus, TAEF2 and the original VAE. Packing all nine neighbors per CUDA thread cut x2plus wall time by 42% at both 512 and 768 with identical PNGs and unchanged peak VRAM.
- **Text conditioning and VAE:**
  - Qwen3 padding skip (saved 2.0–2.8 s), mapped token lookup (encoding RSS 7.93 → 5.79 GiB), INT8 Qwen3 weights with FP32 activations (encoding RSS 5.76 → 3.21 GiB), and exact FP32 embedding export/reuse (`-e` / `--save-embeddings`).
  - **Adaptive Quality conditioning** uses 128, 256 or 512 text rows including the template. Across [portrait and multi-reference checks](docs/encoder-and-vae.md#portrait-and-multi-reference-coverage), adaptive length saved 28–30% wall time at 128 rows (23.2–23.7 vs. 32.8–33.0 s), 14.5% at 256 rows (29.9 vs. 35.0 s on a 202-token portrait), and 16.5–18.4% on two-reference edits (67.2–69.0 vs. 82.4–82.7 s) at 52–76 MiB less VRAM with comparable fidelity. Images can change; use `--text-context 512` for the previous behavior.
  - **TAEF2** is the default for compatible FLUX.2 models, with the original VAE as fallback. At 512×512 it saved about 10 s of decode time and lowered peak VRAM. With the packed 3×3 CUDA kernel, [512×512 reference encoding](docs/encoder-and-vae.md#edit-fidelity-and-multi-reference-validation) took 0.3 s for TAEF2 versus [4.7 s isolated (~5.6 s before stride-2 offload) for the CUDA-offloaded original encoder](docs/encoder-and-vae.md#tiled-fp32-original-vae-encode) (down from 16.1–16.5 s on CPU); use `--encoder original` for small in-place lettering or multi-pass edit chains. Z-Image and FLUX.3 keep their original VAEs. Hybrid mode tiles 3×3 VAE encode (stride 1 and 2) and decode convolutions on GPU unless `IRIS_CUDA_VAE=0`.
  - **Reference caching.** Interactive FLUX.2 edits reuse exact reference encodings across prompts. Up to four entries share 8 MiB of host memory. Library clients can opt in with `iris_set_reference_cache(ctx, 1)`.
  - **Predicted previews.** Multi-step FLUX.2 runs can [show or save clean predictions](README.md#saving-intermediate-images) independently of the ordinary step images. A per-context callback allows deferred decoding.
  - **Three-step Quality presets.** [Optional experimental schedules](README.md#three-step-quality-presets) adjust a single evaluation for composition or detail. The CLI, interactive mode and library share the same resolution-dependent grids. Default schedules are unchanged.
  - **[Progressive resolution](README.md#progressive-resolution).** Four-step distilled Klein 4B can start at half size for prompts and edits. At 1024×1024, [Balanced and Refined](docs/mx330-baseline-and-setup.md#progressive-preset-integration) took 44.48 and 55.98 s with saved text on Iris Lite Quality. Both reached the same 983 MiB peak as native sampling.
  - **[Progressive preview](README.md#choose-a-finish-after-the-preview).** The CLI, interactive session and C API can pause before the first resize. Choose either finish, keep the prediction or discard the seed. [Time to preview](docs/mx330-baseline-and-setup.md#choosing-a-progressive-finish) was 11.12 s median with saved text for a 1024×1024 target. Both finishes matched uninterrupted generation exactly.
- **[2× upscaling](README.md#upscaling).** Fast uses Lanczos for final images or intermediate previews. Quality combines Real-ESRGAN x2plus detail with Lanczos color and protects highlights and shadows. Both work on saved files and generated images. The hybrid CUDA path reuses the bounded workspace and [processes the last layers in strips](docs/mx330-baseline-and-setup.md#integrated-2x-upscaling).
- **Host RAM reductions:**
  - Transformer page release after sampling (`madvise(MADV_DONTNEED)` on Linux), one-pass VAE scratch, and 32 MiB RGB convolution tiles (peak RSS 7.36 → 5.46 GiB).
  - Mapped shared transformer weights and 512-row tiled FP32 modulation (4-step 512×512 peak RSS 5.46 → **4.47 GiB** saved embedding, **4.50 GiB** fresh prompt; **~4.2 GiB** with TAEF2).
- **Device CUDA backend (`make cuda`, `make cuda-portable`):**
  - [Compact INT8 desktop runs](#compact-models-on-desktop-cuda) on Volta/Turing (SM 7.x in IEEE FP16 with FP32 accumulation) and Ampere/Ada/Blackwell (SM 8.0+ in BF16 with FlashAttention). Qwen3 and FLUX.2 keep row-scaled INT8 projections on the device or stream them as needed. Each stage reuses one 16-bit projection buffer. The transformer retains a subset of blocks when memory is tight and overlaps uploads for streamed single blocks.
  - Shared FP32 CUDA TAEF2 encode and decode with full-frame and strip execution. The device build releases the workspace after each call and falls back to CPU if allocation fails. On Linux, fully resident INT8 and BF16 transformers and Qwen3 release mapped host pages after upload.
  - [Decoder-aware block placement and prompt reuse](#cuda-streaming-and-prompt-reuse), direct BF16 uploads (with in-place BF16→FP16 conversion on SM 7.x), and GPU decode retries after releasing the encoder and then the transformer.

### Dropped or superseded

- **Reusing block corrections across steps.** Reusing S3–S19 on steps 2 and 4 saved time over four full steps. Three full steps were faster on both prompts and stayed closer to the original images at 14 MiB less sampled peak VRAM. [Comparison with matched skips](docs/block-residency-and-chaining.md#reusing-block-corrections-across-steps)
- **Selective block skipping.** At roughly three-step runtime, four steps with 28 block calls removed distorted a portrait and shop sign. Keep all blocks and use `--steps 3` for faster Quality generation. [Profile and comparison](docs/block-residency-and-chaining.md#selective-block-skipping)
- **Chaining double blocks.** The estimated four-step saving was 0.24 s in FP32 and 0.44 s in INT8. Keep activations on CUDA within each double block and hand off to the host between blocks. [Trial](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks)
- **Mixed Q5_K / Q6_K MLPs.** Splitting single-block inputs cost about 3.85 s over four steps. Keeping those inputs fused in INT8 with Q5_K double MLPs and Q6_K Qwen3 gave an estimated 6.48 GiB model, no clear speed gain and worse geometry on one seed. Keep the shipped INT8 recipe. [Calibration](docs/quantization.md#calibrated-q5_k-and-q6_k-mlp-weights) · [Combined runs](docs/quantization.md#fused-int8-single-blocks-with-q5_k-double-blocks-and-q6_k-qwen3)
- **VRAM weight caching across steps (BF16 / INT8):** Retaining up to 847 MiB skipped ~2.5 GiB of uploads but added no gain in BF16 and ≤0.55 s in INT8 at +504–878 MiB VRAM. [VRAM controls](docs/quantization.md#fixed-precision-vram-controls)
- **Extra 32 MiB host buffer for BF16 uploads.** Saved 2.54 s in two projections, swamped by end-to-end variance. [Log](docs/mx330-baseline-and-setup.md#double-buffered-weight-upload-dropped)
- **Prefetching next single-block projection (2nd stream):** Saved 1.57 s (1.5%) at +72 MiB VRAM and +72 MiB pinned staging. [Log](docs/block-residency-and-chaining.md#prefetching-the-next-single-block-projection-dropped)
- **Chained FP32 double-block MLPs:** Superseded by full within-block double-block residency. [Log](docs/block-residency-and-chaining.md#dropped-and-superseded-transformer-trials)
- **Chained FP32 VAE residual blocks:** Saved only 0.43 s in blocks / 0.63 s full decode. [Log](docs/encoder-and-vae.md#chained-fp32-vae-residual-blocks-dropped)
- **Qwen3 MLP chaining:** Estimated ~0.64 s saving while requiring GPU SwiGLU. [Log](docs/encoder-and-vae.md#qwen3-projection-profile-mlp-chaining-dropped)
- **4-bit unpack-to-INT8 on device:** Slower, higher VRAM, and ~3× worse SwiGLU L2 error than direct `Q4_K`. [Microbenchmark](docs/quantization.md#full-size-4-bit-mlp-projection-microbenchmark)
- **Legacy INT8 sidecars (`IRIS_CUDA_INT8_WEIGHTS`):** Retained in code for compatibility while standalone compact checkpoints (Quality / Fast) are the supported path. [Historical recipes](docs/quantization.md#historical-intermediate-recipes-and-legacy-sidecars)

### Validation results

- **Upscaling.** [Four x2plus tiles versus one](docs/mx330-baseline-and-setup.md#checking-x2plus-tile-joins) on a station sign differed by at most 1/255 per channel, with no visible seam. Keep the current overlap. [GFPGAN](docs/mx330-baseline-and-setup.md#face-restoration-with-gfpgan) remains experimental given the changes to facial features.
- **Fast resolution.** Keep 512×512 as the default. In the [tea and violin checks](docs/mx330-baseline-and-setup.md#fast-geometry-at-three-resolutions), 384 lost object separation and 768 still had geometry errors.
- **High-resolution reference fidelity.** Keep the existing reference limit. Both the [1024 sweater edit](docs/mx330-baseline-and-setup.md#full-size-cuda-reference-trial) (`125.92 → 206.16 s`) and the [finished 1024 station edit](docs/mx330-baseline-and-setup.md#station-lettering-at-step-two) (`117.56 → 202.73 s`, `1,001 → 1,315 MiB` VRAM) showed tighter local alignment with a full 1024 reference, while standard 720 sizing already kept `VERONA` and the clock Roman numerals readable.
- **High-resolution presets & CPU TAEF2.** On a [rectangular 1024×768 café scene](docs/mx330-baseline-and-setup.md#rectangular-1024x768-preset-comparison) with saved text, `512×384 + x2plus` (`32.49 s`, `311 MiB`) and `Balanced` (`38.23 s`) inherited half-res framing and lettering errors, `Refined` (`54.99 s`) repaired the lettering cleanly while saving 20 s over `Native` (`74.93 s`), and only `Native` kept full-res global composition. Outside hybrid CUDA (`IRIS_CUDA_VAE=0`, 4 OpenBLAS threads), [CPU TAEF2](docs/encoder-and-vae.md#taef2-on-cpu-openblas) cut 512×512 encode 3.5× (`29.19 → 8.23 s`) and decode 4.7× (`40.82 → 8.68 s`) while halving RSS (`2.00–2.39 → 0.95 GiB`).

## Performance roadmap

### CUDA and portability milestones

1. **Desktop INT8 CUDA — complete on the two test cards.** [Quality and Fast checks](#compact-models-on-desktop-cuda) cover GPU TAEF2, high resolutions, repeated prompts, original VAE eviction and constrained VRAM. The exit criteria were checked outputs and first/repeat time, RAM and VRAM measurements on 8 and 16 GiB. Revisit tuning when a real workload shows a bottleneck or regression.
2. **BF16 desktop comparison — complete for distilled Klein 4B.** [Original VAE measurements](#bf16-on-desktop-cuda) show faster partial residency on 8 GiB and similar resident performance on 16 GiB. Keep 512 text rows by default. Adaptive padding changes the image and remains opt-in.
3. **Unified CUDA — desktop and MX330 checks complete.** [Desktop runs](#unified-cuda-selection) cover both GPUs, constrained memory, changing resolutions and allocation failures. On the [2 GiB MX330](docs/mx330-baseline-and-setup.md#unified-cuda-on-the-mx330), CUDA 12.4 automatic mode selected hybrid for Quality, Fast and a Quality edit. All three matched the retired hybrid-only build byte for byte with the same sampled peak VRAM. Use `make cuda GPU_ARCH=sm_61` on this laptop. The unified binary supports `--cuda-mode hybrid` for manual selection.
4. **Volta/Turing FP16 device backend & portable multi-arch builds — complete on desktop `compute_75` checks.** Hybrid offload optimizations (`transposed_*`, `int8_panels`, `long_attention`, `pack_attention_qk` in `iris_cuda_offload.cu`) are enabled for all `SM 6.0+` GPUs and arbitrary head counts; `make cuda-portable` builds multi-arch `-gencode` binaries across all supported consumer SMs; and `SM 7.x` GPUs now run the full device backend (`iris_cuda.cu`) in IEEE FP16 (`CUDA_R_16F` + `CUBLAS_COMPUTE_32F`) with in-place BF16→FP16 conversion and direct INT8→FP16 expansion (verified via `GPU_ARCH=compute_75` + `IRIS_CUDA_FP16=1`). Physical Turing (SM 7.5) hardware timing remains to be benchmarked when available.
5. **Next — partial residency & 2-slot streaming for Z-Image and FLUX.3.** Both `iris_transformer_zimage.c` and `iris_transformer_flux3.c` still use all-or-nothing `iris_dev_weights_fit()`. Port the FLUX.2 partial-residency budget and event-ordered `iris_dev_stage_*` 2-slot overlap to both models to make Z-Image 6B and FLUX.3 practical on 6–8 GiB GPUs.
6. **Next — CPU performance and non-CUDA coverage.** Keep [four OpenBLAS threads](docs/mx330-baseline-and-setup.md#fast-on-the-laptop-cpu) for laptop comparisons. [Separate thread counts](docs/mx330-baseline-and-setup.md#cpu-thread-scheduling) nearly saturated the CPU without a repeatable gain. An AVX-512 VNNI prototype cut generation time by [45–55% on two Fast images](docs/mx330-baseline-and-setup.md#avx-512-vnni-projections) and [48% on a four-step Quality portrait](docs/mx330-baseline-and-setup.md#four-step-quality-on-the-laptop-cpu) at 512×512 on the i7-1065G7. Integrate the single-block kernel with runtime CPU detection and a BLAS fallback. Check more prompts and row counts, then evaluate double-block projections. Profile the integrated GPU with a small Vulkan or OpenVINO prototype and assess NPU support if available. Validate the existing ROCm and Metal targets as machines become available.

### Research backlog

- **Alternative sampling.** Broaden [three-step preset validation](docs/mx330-baseline-and-setup.md#three-step-schedules-for-previews-and-finished-images) to more faces, text and edits. For previews that may continue, use the built-in predictions. The [384 → 512 trial](docs/mx330-baseline-and-setup.md#progressive-resolution-with-quality) showed no clear speed advantage over native three-step generation.
- **Smaller networks and images.** Try generating at 384×384 and upscaling to 512×512. If TAEF2 loses important texture or lettering, compare [Black Forest Labs' small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) on saved latents. A distilled text encoder would need to reproduce the three Qwen3 hidden states used for 7,680-wide conditioning.
- **Offload cutoffs.** Profile smaller projections separately. Treat Intel Iris Plus / DirectML as a separate backend investigation.

### Deferred

- **Desktop GUI.** Expose the [progressive finish choice](README.md#choose-a-finish-after-the-preview) and retain Quality predictions for on-demand decoding and saving. Consider [pausing native sampling](docs/encoder-and-vae.md#predicted-previews-during-four-step-quality-sampling) too. Keep cached prompts separate for Quality and Fast. The core library lifecycle (`iris_set_cuda_mode()`, `iris_get_backend_info()`, `libiris.a`, Qwen3 caching/streaming, and decode/encode/upscale VRAM trimming and retry) is now in place; before/during GUI integration, add a mid-generation cancel hook and serialize inference on one worker thread while progress callbacks and `iris_get_error()` remain process-global.
- **Example gallery.** Show Fast, two-step Quality and four-step Quality side by side. Record the prompt, seed, resolution, decoder and generation time. Include examples where Fast changes the composition.
- **Iris Lite Small and further quantization.** Revisit for a concrete RAM or speed target. The [Q4_K input trial](docs/quantization.md#small-trial-with-q4_k-single-block-inputs) chained all 20 single blocks, reduced disk size from 6.87 to 6.18 GiB and lowered saved-embedding peak RSS from 4.48 to 3.79 GiB. Overall VRAM stayed at 599 MiB with the original VAE. If resumed, test outputs in the shared workspace, rerun idle timing pairs and compare several seeds against Quality. [Estimates down to 4.93 GiB](docs/quantization.md#iris-lite-small-size-estimates) remain untested.
- **4 GiB GPUs.** Validate the desktop memory-budget experiments on physical 4 GiB hardware when available. With the decoder-aware TAEF2 reserve, partial residency and 2-slot streaming now fit comfortably under ~3.4 GiB free, though full residency of the 3.79 GiB INT8 transformer still needs smaller weights or more VRAM.
- **Platform validation.** Run full-checkpoint FLUX.3 inference and test Metal and ROCm when hardware and weights are available. Record the model, memory budget and fallback behavior.

## Compact models on desktop CUDA

### Test setup

On 2026-12-29, a fresh process called `iris_generate` twice on the same context
with “A red apple on a wooden table”, 512×512, seed 123, TAEF2, and the
[compact checkpoints](docs/models.md). Linux, CUDA 13.5, `make cuda OPENBLAS=1`,
`OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=4`. First image includes
device initialization and model loading. Both include fresh prompt encoding
and decoding and exclude PNG writing. Peak RSS includes mapped pages.
Per-process VRAM was sampled every 20 ms with `nvidia-smi`. Times are
medians of three pairs per configuration. Memory figures are maxima with
GPU TAEF2. Both cards retained the full transformer. Qwen3 streamed on
the second prompt on the 3070 Ti and stayed resident during encoding on the
5060 Ti.

| Model | GPU | GPU TAEF2 first / repeat | CPU TAEF2 first / repeat | Peak RSS | Peak VRAM |
|---|---|---:|---:|---:|---:|
| Quality, four steps | RTX 3070 Ti | 2.43 / 1.57 s | 4.34 / 3.46 s | 4.80 GiB | 4,682 MiB |
| Quality, four steps | RTX 5060 Ti | 2.29 / 1.41 s | 4.00 / 3.28 s | 4.80 GiB | 7,300 MiB |
| Fast, one step | RTX 3070 Ti | 1.73 / 0.83 s | 3.84 / 2.99 s | 4.81 GiB | 4,664 MiB |
| Fast, one step | RTX 5060 Ti | 1.64 / 0.73 s | 3.76 / 2.78 s | 4.82 GiB | 7,276 MiB |

Each card reproduced its own PNG across the six images per
configuration. Switching TAEF2 between CPU and GPU changed individual
channels by at most 1/255. Releasing the fully uploaded transformer's
mapped host pages reduced peak process RSS from about 7.5 to 4.8 GiB.

Both cards also completed the Fast CLI tram example and repeated 1024×768
Fast generations. With 4 GiB free, both Fast images on each card matched
that card's unrestricted 512×512 result. The two runs took 1.55 / 0.96 s
on the 3070 Ti and 1.50 / 0.86 s on the 5060 Ti.

For comparison, the earlier `make cuda` build at `a715bd6` ran compact
Qwen3 and FLUX.2 on the CPU and took 62.70 / 63.70 s. Moving those stages
to BF16 GPU computation changed mean absolute RGB values by 3.39/255
on the 3070 Ti and 3.91/255 on the 5060 Ti with CPU TAEF2.

### Quality edits and large outputs

The CLI edited the same 512×512 red apple with “Change the apple to a green
apple, keep the wooden table”, seed 123, four steps and a 1024×1024 target.
The loader used a 720×720 reference. In two pairs per card, toggling
`IRIS_CUDA_VAE=0` changed only the TAEF2 placement. Mean absolute RGB
differences cover the finished image, including the effect of encoding
the reference on the denoiser.

| GPU | CPU TAEF2 | GPU TAEF2 | Peak VRAM, CPU → GPU | Mean RGB difference |
|---|---:|---:|---:|---:|
| RTX 3070 Ti | 14.9–15.6 s | 6.4–6.6 s | 5,010 → 5,794 MiB | 0.094/255 |
| RTX 5060 Ti | 14.4–15.3 s | 6.1 s | 5,028 → 5,812 MiB | 0.101/255 |

Both cards completed two consecutive 1536×1024 generations. With the
original VAE at 1024×1024, the 3070 Ti released the transformer and retried
GPU decode successfully. The 5060 Ti kept the transformer resident.

The rectangular TAEF2 reference checks passed on both cards. On the 5060 Ti
with 400 MiB free, 1024×768 strips differed from a full frame by at most
2.15×10⁻⁶ in encoded values and 3.58×10⁻⁷ in decoded floats. At 192 MiB free,
both operations returned control for CPU fallback. Both ran full-frame
again after releasing the temporary allocation.

### Streaming under memory pressure

A temporary allocation left the indicated amount of free VRAM after device
initialization. Each four-step Quality generation matched the corresponding
card's unrestricted PNG byte for byte. Compute speed and bandwidth are those
of the desktop GPUs. The table shows first / second image times across
two runs per budget.

| Free VRAM target | Resident double / single blocks | RTX 3070 Ti | RTX 5060 Ti |
|---|---|---:|---:|
| 5,500 MiB | 5 / 14 | 2.49–2.60 / 1.77–1.84 s | 2.36–2.44 / 1.60–1.66 s |
| 4,096 MiB | 5 / 2 | 2.58–2.80 / 2.06–2.20 s | 2.45–2.66 / 1.90–2.02 s |
| 3,072 MiB | 2 / 0 | 2.98–3.16 / 2.59–2.67 s | 2.79–2.97 / 2.32–2.47 s |
| 2,048 MiB | 0 / 0 | 3.22–3.59 / 2.89–3.07 s | 2.94–3.17 / 2.67–2.76 s |

With 4 GiB free on the 5060 Ti, streaming all weights took 3.55 / 3.16 s.
Retaining five double blocks and two single blocks reduced that to
3.00 / 2.46 s. Alternating two single-block buffers while reusing the
existing pinned upload buffers reduced it further to 2.45–2.66 / 1.90–2.02 s.
The current `make test-cuda-compact` caps the loader's free-memory query at
3,072 and 1,280 MiB so both limits still exercise streaming with TAEF2.
It checks buffer reuse and pixel equality.

## BF16 on desktop CUDA

On 2026-12-29, we compared [antirez/iris.c at df6391e](https://github.com/antirez/iris.c/commit/df6391ea43acad5d5bb89556f75988c8f74de5bf),
the revision merged into Iris Lite, with Iris Lite at `6a887ee` and the BF16
changes. All three used the original distilled FLUX.2 Klein 4B weights,
Qwen3 with 512 rows, the original VAE, “A red apple on a wooden table”,
seed 123 and four steps. Linux, CUDA 13.5, native sm_86 and sm_120 code,
OpenBLAS with four threads and mmap enabled.

Each cell gives **first / repeat seconds** from one warm-filesystem run.
A fresh process called `iris_generate` twice on one context, encoding the
prompt each time. The first time includes device and model setup. Both
include decoding and exclude saving the PNG. The initial cold read took
34.84 s on the 5060 Ti at 512 and is excluded. We stopped upstream runs
when the log reported CPU fallback.

| GPU | Size | Upstream | Iris Lite 6a887ee | New default |
|---|---|---:|---:|---:|
| RTX 3070 Ti 8 GiB | 512² | FLUX CPU fallback | 6.74 / 6.08 | 4.26 / 3.13 |
| RTX 3070 Ti 8 GiB | 1024² | FLUX CPU fallback | 9.54 / 9.02 | 6.52 / 6.12 |
| RTX 5060 Ti 16 GiB | 512² | 3.59 / 2.30 | 3.36 / 2.05 | 3.48 / 2.05 |
| RTX 5060 Ti 16 GiB | 1024² | 6.28 / Qwen3 CPU fallback | 6.02 / 4.70 | 6.12 / 4.70 |

All completed default runs matched the earlier fork's RGB pixels exactly
on the same GPU, including the upstream outputs. On the 3070 Ti, the new
loader kept all five double blocks and nine of twenty single blocks in
VRAM on the first image. It uses the same free-memory budget and alternating
upload buffers as INT8. At 1024 the VAE released the transformer to retry
GPU decode. The second image reloaded five double and three single blocks.
The times above include that retry. On the 5060 Ti, all transformer blocks
stayed resident and Qwen3 streamed on the 1024 repeat.

**Memory trade-off.** On the 3070 Ti at 512, sampled process VRAM grew
from 2,256 to 6,702 MiB. At 1024 it went from 6,632 to 6,028 MiB. The
5060 Ti used 13,548 and 13,670 MiB respectively before and after the
change. Samples came from `nvidia-smi` every 20 ms and can miss brief peaks.
On Linux, releasing read-only transformer pages after sampling reduced
peak process RSS across the two images from 13.7 to 8.6 GiB on both cards.
The files remain mapped and the OS can keep them in its page cache.

### Isolated BF16 checks

- **Transfers.** At 512 on the 3070 Ti, retaining blocks with serial
  transfers took 4.59 / 3.64 s. Alternating two buffers took 4.18 / 3.12 s.
  At 1024 the same change took 7.58 / 7.98 s down to 6.54 / 6.12 s.
  `make test-cuda-bf16 MODEL_DIR=flux-klein-4b` compares pixels and counts
  buffer refreshes with 6 and 2 GiB caps on the loader's free-memory query.
  On the 5060 Ti, the counts were 88 and 144 respectively. Both outputs
  matched unrestricted generation at 256×192. These caps simulate a loader
  decision, while the actual hardware still has 16 GiB.
- **Fusion.** A temporary 3,072-wide kernel combined a single block's
  gated residual with the next block's normalization. It matched RGB pixels
  on the 5060 Ti. Repeat time was 2.04 s at 512 and 4.65 s at 1024, within
  1% of the default in this pair. We left the specialization out.
- **Adaptive conditioning.** The 19-token prompt used 128 rows with
  `--text-context adaptive`. At 512, first / repeat times were 3.98 / 2.93 s
  on the 3070 Ti and 3.16 / 1.75 s on the 5060 Ti. At 1024 they were
  6.31 / 5.80 s and 5.71 / 4.31 s. The apple remained recognizable, but its
  outline and highlights shifted. Mean absolute RGB differences from 512
  rows ranged from 12.62 to 22.69 out of 255 across these four comparisons.
  This single prompt cannot establish general image quality.

## Unified CUDA selection

The [unified build](README.md#cuda-execution-modes) uses the selected
GPU's compute capability, then checks memory separately for Qwen3 and the
FLUX.2 transformer. The transformer waits until the prompt, image and
reference row counts are known. The estimate includes shared matrices,
any INT8 expansion space, activations, temporary blocks and 256 MiB of
headroom. Block caching accounts for decoder workspace and the largest
set of streamed weights needed at once. The original VAE keeps the 2 GiB
minimum. TAEF2 can use a smaller reserve and decode large images in
strips. If streaming would exceed free
memory, automatic mode uses the hybrid FLUX.2 path. A failed device upload
or allocation can also switch the denoiser to hybrid for the rest of the
sampling run. The next generation can try device execution again.

### Matched runs on 2026-12-29

Linux, CUDA 13.5, native sm_86 and sm_120 code, four OpenBLAS threads.
One warm-filesystem CLI run per cell, wall seconds including startup,
prompt encoding, decoding and saving. All runs used “A red apple on a
wooden table”, seed 123, 512×512 and the model's default text context.
Quality and BF16 used four steps, Fast used one. Compact runs used TAEF2,
BF16 used the original VAE. The edit added a 512×512 apple reference
(1,024 extra rows). The reference increased estimated activation memory
from 127 to 236 MiB.

| GPU | Workload | Auto | Forced stream | Forced hybrid |
|---|---|---:|---:|---:|
| RTX 3070 Ti | Quality | 2.60 | 3.37 | 3.67 |
| | Fast | 1.90 | 1.70 | 1.65 |
| | BF16 | 4.41 | 5.86 | 11.31 |
| | Quality edit | 3.30 | — | 4.99 |
| RTX 5060 Ti | Quality | 2.35 | 3.05 | 3.70 |
| | Fast | 1.73 | 1.60 | 1.64 |
| | BF16 | 3.54 | 5.39 | 12.05 |
| | Quality edit | 3.00 | — | 4.96 |

Auto and forced streaming matched device pixels from `bf053f7` on each
card. Forced hybrid matched the same revision's `make cuda-offload` pixels.
Comparing automatic with hybrid instead, mean absolute RGB differences
ranged from 0.38 to 4.04 out of 255. Device execution uses BF16 internally
and hybrid generally uses FP32. Keep the execution mode consistent when
comparing images. For Quality at 512, process VRAM sampled every 20 ms
on the 5060 Ti peaked at 4,696 / 1,114 / 512 MiB for auto / stream / hybrid.

Fast has only one denoising step, so retaining weights can cost time on
the first image. In a separate two-call `iris_generate` test, the second
Fast image on the 3070 Ti took 0.86 / 1.27 / 1.37 s in auto / stream /
hybrid. On the 5060 Ti it took 0.76 / 1.13 / 1.36 s. Keep the resident
default when memory permits. Use the override to compare one-shot workloads.

### Memory pressure and recovery

These measurements predate the decoder-aware reserve below.

A temporary GPU allocation on the 5060 Ti reduced free VRAM after
initialization. This exercises memory pressure with desktop compute and
bandwidth. With Quality at 512, 4 GiB free kept five double blocks and two
single blocks resident. At 2 GiB all blocks streamed. Both runs matched
unrestricted pixels. With 766 MiB free, Qwen3 streamed, FLUX.2 used hybrid
and TAEF2 decoded on the device. Both images matched each other and differed
from unrestricted device output by 2.81/255 mean absolute RGB.

With about 1,280 MiB free, three generations in **one context** switched
from streaming at 512 to hybrid at 1024 and back to streaming at 512.
Estimated requirements were 1,151 and 1,477 MiB. Both 512 images matched
the unrestricted 512 output. The 1024 image matched a separate constrained
hybrid-denoiser run.

`make test-cuda-policy` checks the routing rules without a GPU.
`make test-cuda-compact` and `make test-cuda-bf16` also compare low-budget
selection with a failed device upload. Both paths must complete all 80
single blocks through hybrid CUDA with identical pixels. With no visible
GPU, a 64×64 Fast run with saved embeddings matched forced CPU output.
The [physical MX330 comparison](docs/mx330-baseline-and-setup.md#unified-cuda-on-the-mx330)
separately validates automatic hybrid selection on Pascal.

### CUDA streaming and prompt reuse

Compared with `73711a6` on Linux, using a unified build for SM 8.6 and
12.0, four OpenBLAS threads, Quality INT8, TAEF2, 512×512, seed 123 and
four steps. Each run used one context and three different prompts. The
table gives mean wall seconds for the second and third `iris_generate`
calls, including fresh encoding and decoding. The 3 and 2 GiB runs
subtracted a fixed offset from reported free memory after initialization
so subsequent allocations still counted against the budget.

| Card | Free VRAM at start | Before | After | Resident double / single after |
|---|---|---:|---:|---:|
| RTX 3070 Ti | Unrestricted | 1.69 | 1.30 | 5 / 20 |
| RTX 3070 Ti | 3 GiB | 2.88 | 1.47 | 5 / 6 |
| RTX 3070 Ti | 2 GiB | 3.24 | 1.67 | 3 / 1 |
| RTX 5060 Ti | Unrestricted | 1.44 | 0.87 | 5 / 20 |
| RTX 5060 Ti | 3 GiB | 2.60 | 1.36 | 5 / 6 |
| RTX 5060 Ti | 2 GiB | 2.89 | 1.56 | 3 / 1 |

All 18 outputs matched the unrestricted baseline RGB bytes on the same
card. Separate temporary allocations on the 5060 Ti left 3 and 2 GiB
actually free and reproduced those placements and pixels. Bandwidth and
compute remain those of the desktop GPU. The one-shot CLI also matched
the previous build's PNGs on both GPUs for Quality, Fast and original
Klein 4B BF16.

- CUDA expands aligned INT8 matrices eight weights per thread, with scalar
  handling for other layouts. Two 2 MiB pinned buffers feed device uploads.
  Events protect each reusable layer or block until compute finishes with
  it. Double blocks share a single pair of text and image buffers.
- Distilled one-shot CLI runs stream Qwen3. The interactive CLI and C API
  can retain the encoder across fresh prompts when both models fit. The
  5060 Ti retained Quality's encoder, while the 3070 Ti streamed repeat
  prompts. The denoiser takes priority under pressure.
- A separate resident BF16 check on the 5060 Ti used one 4×4 latent
  denoising step with 128 text rows. Releasing mapped pages immediately
  after upload reduced Linux process RSS after the step from 8.46 to
  1.12 GiB. Peak RSS during loading was 8.46 and 7.96 GiB respectively.
  The output matched exactly and a subsequent CPU step succeeded.
- Keep padded keys on the device path. Trimming trailing masked keys in
  a 128-row test changed the 5060 Ti result by 2.006/255 mean absolute RGB
  with no measurable encoding gain.

### SM 7.x (Volta / Turing) FP16 device backend

GPUs with compute capability 7.x (GTX 1650/1660, RTX 2060–2080 Ti,
MX450/550, Volta) lack native BF16 tensor cores, so `iris_cuda.cu` runs
them in IEEE FP16 (`CUDA_R_16F` inputs with `CUBLAS_COMPUTE_32F` FP32
accumulation and tiled cuBLAS attention, clamping casts to ±65,504 while
preserving NaN). Uploaded BF16 weights convert in place on the active
upload/compute stream (`iris_dev_convert_bf16`) with zero extra VRAM, and
INT8 weights expand directly to FP16. Pascal (`SM 6.x`) stays on the
tuned FP32 hybrid path (`iris_cuda_offload.cu`), whose layout, panel, and
attention optimizations are enabled for all `SM 6.0+` GPUs and arbitrary
head counts (covering both 24-head 4B and 32-head 9B).

- **Dynamic range & `compute_75` PTX verification (RTX 3070 Ti & RTX 5060 Ti):**
  Across Qwen3, FLUX.2 Quality, Fast, img2img, and the original VAE, peak
  activation magnitude stayed below 16,360 (well within FP16's 65,504
  limit; zero overflows or NaN/Inf across >100B casts, and clamped vs
  unclamped outputs matched bit-for-bit).
- **Fidelity vs FP32 hybrid:** Compiled strictly with `-arch=compute_75`
  Turing PTX and run with `IRIS_CUDA_FP16=1`, Qwen3 embedding MAE dropped
  from 0.036–0.041 (BF16) to 0.0037–0.0054 (FP16), and 512×512 RGB MAE vs
  FP32 dropped from 3.59–4.34/255 (BF16) to 1.68–2.36/255 (FP16) on
  Quality (TAEF2 and original VAE).
- **Streaming & parity:** `IRIS_CUDA_FP16=1 make test-cuda-compact`
  passed on both the RTX 5060 Ti (native) and RTX 3070 Ti
  (`GPU_ARCH=compute_75`), matching bit-exact INT8→FP16 expansion, staged
  BF16→FP16 conversion, partial-residency/streaming outputs, Qwen3
  caching, original VAE retries, and hybrid fallback. Physical SM 7.5
  hardware throughput remains to be benchmarked.

## Current MX330 baseline snapshot

End-to-end 512×512, 4 OpenBLAS threads, GeForce MX330 (2 GiB VRAM, WSL2).
Fresh wall time includes prompt encoding. The [paired Quality runs](docs/encoder-and-vae.md#portrait-and-multi-reference-coverage)
used TAEF2 on `482f55c`. Ranges cover different scenes. The portrait
RSS ranges cover all three portraits at each context setting.

| Model / configuration | Steps | Fresh wall time | Peak RSS | Sampled peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Quality, two short portraits (auto, 128 rows) | 4 | 23.22–23.68 s | 4.16–4.17 GiB | 363 MiB |
| Same portraits (512 rows) | 4 | 32.83–32.97 s | 4.20 GiB | 439 MiB |
| Quality, 202-token portrait (auto, 256 rows) | 4 | 29.93 s | 4.16–4.17 GiB | 387 MiB |
| Same portrait (512 rows) | 4 | 35.00 s | 4.20 GiB | 439 MiB |
| Quality, two edits with two references each (auto, 128 rows) | 4 | 67.23–69.03 s | 4.24 GiB | 777 MiB |
| Same edits (512 rows) | 4 | 82.42–82.71 s | 4.27 GiB | 853 MiB |

Earlier 512×512 measurements used different prompts and builds. Fast
and two-step Quality used TAEF2. The BF16 row predates layout tuning.

| Model / configuration | Steps | Fresh wall time | Peak RSS | Sampled peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Fast (compact INT8 RDM) | 1 | 11.24 s (median, 4 prompts) | ~4.15–4.16 GiB | 345 MiB |
| Quality (512 rows) | 2 | 25.49 s (median, 4 prompts) | ~4.19 GiB | 439 MiB |
| Expanded INT8 (pre-compact, orig. VAE) | 4 | 67.66 s (2-run avg) | 7.93 GiB | 599 MiB |
| BF16 / FP32 (pre-compact, orig. VAE) | 4 | 119.23 s (2-run avg) | 10.63 GiB | 603 MiB |

Remaining limits on the MX330:
- **GPU compute** is the main speed limit (earlier profiles measured ~24 s of GEMMs before layout tuning and 7.82 s of tiled attention before Q/K packing).
- **Host RAM / disk I/O** is the main usability limit on low-RAM laptops; denoising now sets peak RSS (~4.2–4.5 GiB with compact INT8, excluding OS and GPU memory).
- **VRAM (2 GiB)** peaked at 345–439 MiB for 512×512 text-to-image with TAEF2 and 777–853 MiB for the two-reference edits. Larger images raise workspace requirements.

## System map and terminology

- **Within-block activation residency:** Keeping intermediate tensors on CUDA *inside* a single block execution (returning hidden state to host at block boundaries).
- **Across-block chaining:** Keeping the hidden state and precomputed modulation on CUDA *across* consecutive blocks (`IRIS_CUDA_SINGLE_CHAIN`), avoiding per-block CPU AdaLN, gated residuals, and PCIe round-trips.
- **Weight caching / residency:** Retaining weight matrices in VRAM across denoising steps (distinct from activation residency; dropped on 2 GiB VRAM).

Key hybrid files:
- [`iris_transformer_flux.c`](iris_transformer_flux.c): `flux_forward_internal` routes txt2img and reference-image generation through the same FLUX.2 stages (`[text, target, references]`).
- [`iris_cuda_offload.cu`](iris_cuda_offload.cu): `iris_cuda_offload_single_block` shares a workspace and scheduler across precision variants; `project_int8_device` and `device_attention` serve eligible hybrid operations.

### Optimization coverage matrix (FLUX.2 Klein 4B, hybrid CUDA)

The editing column applies to ordinary Klein; Fast is text-to-image only
and shares the same block schedules with a 48-row text path.

| Optimization / Stage | FP32 (BF16) | Compact / INT8 | Q4_K | txt2img | img2img / multi-ref | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Progressive resolution | Optional | Optional (Quality) | — | Yes | Yes | [Four-step distilled Klein 4B](docs/mx330-baseline-and-setup.md#progressive-preset-integration) |
| Step-2 finish choice | Optional | Optional (Quality) | — | Yes | Yes | [Before the first progressive resize](docs/mx330-baseline-and-setup.md#choosing-a-progressive-finish) |
| Single blocks — within-block residency | Default | Default | Scratch | Yes | Yes | [Log](docs/block-residency-and-chaining.md#within-block-activation-residency--single-blocks) |
| Single blocks — across-block chaining | Default | Default | [Scratch, inputs only](docs/quantization.md#small-trial-with-q4_k-single-block-inputs) | Yes | Yes | `IRIS_CUDA_SINGLE_CHAIN=0` disables · [Log](docs/block-residency-and-chaining.md#across-block-chaining--single-blocks--cuda-event-profiling) |
| Single blocks — fused INT8 SwiGLU | N/A | Default | N/A | Yes | Yes | `IRIS_CUDA_SINGLE_BLOCK=0` selects CPU SwiGLU · [Log](docs/block-residency-and-chaining.md#chained-int8-single-block-swiglu) |
| Transposed BF16 single & double MLPs | Default (SM 6.0+, ≥768 rows) | — | — | Yes | Yes | [Integration](docs/block-residency-and-chaining.md#bf16-layout-integration) · `IRIS_CUDA_TRANSPOSED_BF16=0` disables |
| Transposed INT8 fused input & output | — | Default (SM 6.0+, ≥512 tok) | — | Yes | Yes | [Input](docs/block-residency-and-chaining.md#transposed-int8-fused-input-weights) · [Output](docs/block-residency-and-chaining.md#transposed-int8-single-block-output-weights) |
| Transposed INT8 double-block MLPs | — | Default (SM 6.0+, ≥512 rows per stream) | — | Yes | Yes | [Measurements](docs/block-residency-and-chaining.md#transposed-int8-double-block-mlp-weights) · `IRIS_CUDA_TRANSPOSED_DOUBLE_MLP=0` disables |
| Overlapped INT8 uploads and transposes | — | Default for transposed projections | — | Yes | Yes | [Measurements](docs/block-residency-and-chaining.md#int8-weight-streaming-and-double-buffering) · `IRIS_CUDA_OVERLAP_UPLOADS=0` restores serial uploads |
| Overlapped INT8 uploads and matrix multiplication | — | Default with overlapped transposed uploads | — | Yes | Yes | [Panel integration](docs/block-residency-and-chaining.md#int8-panel-integration) · `IRIS_CUDA_INT8_PANELS=0` restores a full matrix multiplication |
| Double blocks — within-block residency | Default | Default | No | Yes | Yes | Enabled when workspace fits · [Log](docs/block-residency-and-chaining.md#within-block-activation-residency--double-blocks) |
| Double blocks — across-block chaining | Scratch | Scratch | — | Scratch | Scratch (INT8) | ~0.24–0.44 s 4-step est. · [Log](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks) |
| Double-to-single transition | Host handoff | Host handoff | — | Yes | Yes | Host concatenates text and image states |
| Mapped shared weights & tiled AdaLN | Default (mmap) | Default (mmap) | Untested | Yes | Yes | 512-row tiles · [Log](docs/block-residency-and-chaining.md#host-ram-during-denoising) |
| Tiled GPU attention & joint attention | Default | Default (FP32) | FP32 (scratch) | Yes | Yes | Packed Q/K + long-seq on SM 6.0+ · [Log](docs/block-residency-and-chaining.md#pascal-fp32-attention-tuning) |
| Transformer INT8 quantization (100 mats) | Baseline | Compact (Quality/Fast) | Scratch single-in | Yes | Yes | [Quality/Fast](docs/models.md) · [Experiments](docs/quantization.md) |
| Qwen3 padding skip & mapped lookup | Default | Default | Same | Yes | Yes | [Log](docs/encoder-and-vae.md#mapped-token-lookup-and-packed-flux2-encoder) |
| Qwen3 INT8 weights (FP32 activations) | Optional | Compact (Quality/Fast) | Independent | Yes | Yes | [Log](docs/encoder-and-vae.md#int8-qwen3-weights) |
| Adaptive text length | — | Quality default | — | Yes | Yes | [128 / 256 / 512 rows](docs/encoder-and-vae.md#portrait-and-multi-reference-coverage) · Fast stays at 48 |
| CLI exact embeddings (`-e`) | Supported | Supported | Scratch | Yes | — | [Log](docs/encoder-and-vae.md#qwen3-padding-skip-and-exact-embedding-reuse) |
| TAEF2 output decoder | Auto if installed | Auto if installed | Same | Yes | Yes | [Decoder checks](docs/encoder-and-vae.md#taef2-integration) |
| FLUX.2 clean predictions | Optional | Quality optional | — | Yes | Yes | [Display, saving and latent capture](docs/encoder-and-vae.md#prediction-integration) |
| TAEF2 reference encoder | Auto if installed | Quality auto if installed | — | — | Yes | `--encoder original` for small text or chained edits · [Integration](docs/encoder-and-vae.md#taef2-encoder-integration) · [Validation](docs/encoder-and-vae.md#edit-fidelity-and-multi-reference-validation) |
| Exact reference reuse | Interactive | Quality interactive | — | — | Yes | [Reference cache](docs/encoder-and-vae.md#exact-reference-reuse) · FLUX.2 only |
| Original VAE tiled 3×3 GPU convs | Fallback / explicit | Fallback / explicit | Same | Yes | Yes | Encode & decode; `--encoder original`, `--decoder original`, `IRIS_CUDA_VAE=0` · [Decode](docs/encoder-and-vae.md#tiled-fp32-vae-decode) · [Encode](docs/encoder-and-vae.md#tiled-fp32-original-vae-encode) |
| Shared 3×3 neighborhood packing | Default | Default | Independent | Yes | Yes | [x2plus, TAEF2 and original VAE](docs/mx330-baseline-and-setup.md#packing-3x3-neighborhoods-on-cuda) · `make test-cuda-conv` |
| Host RAM release during final decode | Default | Default | Untested | Yes | Yes | `MADV_DONTNEED` + 32 MiB RGB tiles · [Log](docs/encoder-and-vae.md#host-ram-during-final-decode) |

## Topic documentation index

- [Model recipes, shared installation, and release checklist](docs/models.md)
- [MX330 baseline, hardware setup, and step-count scaling](docs/mx330-baseline-and-setup.md)
- [Transformer attention, within-block residency, and across-block chaining](docs/block-residency-and-chaining.md)
- [Quantization experiments, GGUF comparisons, Q4_K, and historical recipes](docs/quantization.md)
- [Text encoding, reference images and VAE decoding](docs/encoder-and-vae.md)
- [Integration results (8 GiB / 16 GiB) and historical upstream comparisons](docs/historical-comparisons.md) · [Historical Apple Silicon log](SPEED.md)
- [Chronological experiment index](BENCHMARKS.md)

## Validation guidelines

- For laptop speed comparisons, warm the model cache, alternate baseline and candidate runs, record GPU clocks/temperatures, Windows CPU/RAM activity, and WSL swap I/O, and use CUDA events for kernel timings. Repeat pairs with host stalls before drawing wall-time conclusions.
- Use the smallest check that measures the change: for lossless encoder work, compare exported FP32 embeddings byte for byte; reserve full image comparisons for changes affecting output quality or end-to-end metrics.
