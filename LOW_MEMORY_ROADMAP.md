# Iris Lite low-memory roadmap and system map

Iris Lite aims to make image generation practical on laptops and desktops with limited RAM or VRAM. This document is the live **system map, optimization coverage matrix, and roadmap**. Detailed experiment logs live by topic under `docs/` and in the [chronological benchmark index](BENCHMARKS.md).

## Terminology

To avoid conflating separate mechanisms across the codebase and logs:

- **Within-block activation residency:** Keeping intermediate tensors on CUDA *inside* a single block execution (returning the hidden state to the host at block boundaries).
- **Across-block chaining:** Keeping the hidden state (and precomputed modulation) on CUDA *across* consecutive blocks (`IRIS_CUDA_SINGLE_CHAIN`), avoiding per-block CPU AdaLN, gated residuals, and PCIe round-trips.
- **Weight caching / residency:** Retaining weight matrices in VRAM across denoising steps (distinct from activation residency; tested and dropped on 2 GiB VRAM—see [VRAM controls](docs/quantization.md#fixed-precision-vram-controls)).

## Shared hybrid CUDA execution

`flux_forward_internal` routes text-to-image and reference-image generation
through the same FLUX.2 stages. Reference latents follow target latents in
the image stream. The single blocks receive the combined
`[text, target, references]` sequence.
[`iris_transformer_flux.c`](iris_transformer_flux.c)

`iris_cuda_offload_single_block` shares a workspace and scheduler across
precision variants. The kernels in `project_int8_device` and
`device_attention` also serve other eligible hybrid operations. Tune shared
kernels here and verify their use through both generation routes.
[`iris_cuda_offload.cu`](iris_cuda_offload.cu)

## Optimization coverage matrix (CUDA hybrid offload)

Current status on the FLUX.2 Klein 4B hybrid build (`make cuda-offload`).
The route columns describe the production FP32 and INT8 paths. The
default CUDA stages run when the shapes, available weights, and workspace
allow them. The editing column applies to ordinary Klein. Fast v1 is
text-to-image only. It also uses the shared block schedules, with a
48-row text path for Qwen3 and the transformer.

| Optimization / Stage | FP32 (BF16 weights) | Expanded INT8 | Q4_K | txt2img | img2img / multi-ref | Status & reference |
|---|---|---|---|---|---|---|
| **Single blocks — within-block residency** | Default | Default | Scratch (`04d10ab`) | Yes | Yes | Unified runner (`8bc094b`) · [Block residency & chaining](docs/block-residency-and-chaining.md#within-block-activation-residency--single-blocks) |
| **Single blocks — across-block chaining** | Default | Default | Untested | Yes | Yes | Default (`IRIS_CUDA_SINGLE_CHAIN=0` disables) · [Chaining](docs/block-residency-and-chaining.md#across-block-chaining--single-blocks--cuda-event-profiling) |
| **Single blocks — fused INT8 SwiGLU epilogue** | N/A | Resident and separate CUDA projections | N/A | Yes | Yes | `IRIS_CUDA_SINGLE_BLOCK=0` selects CPU SwiGLU · [SwiGLU](docs/block-residency-and-chaining.md#chained-int8-single-block-swiglu) |
| **Fused QKV/MLP input — transposed INT8 weights** | — | Default (SM 6.1, ≥512 tokens) | — | Yes | Yes | Resident and separate CUDA projections · [Transposed weights](docs/block-residency-and-chaining.md#transposed-int8-fused-input-weights) |
| **Single-block output — transposed INT8 weights** | — | Default (SM 6.1, ≥512 tokens) | — | Yes | Yes | Resident and separate CUDA projections · [Transposed weights](docs/block-residency-and-chaining.md#transposed-int8-single-block-output-weights) |
| **Double blocks — within-block residency** | Default | Default (INT8 MLP, BF16 or INT8 attention weights) | No | Yes | Yes | Enabled when workspace fits · [Double blocks](docs/block-residency-and-chaining.md#within-block-activation-residency--double-blocks) |
| **Double blocks — across-block chaining** | Scratch | Scratch | — | Scratch | Scratch (INT8) | Median four-step estimates were 0.24 s FP32 and 0.44 s INT8 on the MX330 · [Double-block chaining](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks) |
| **Double-to-single transition** | Host handoff | Host handoff | — | Yes | Yes | The host concatenates the text and image states before the single blocks. |
| **Mapped shared projections and tiled AdaLN modulation** | Default with mmap | Default with mmap | Untested | Yes | Yes | Single blocks share one modulation projection per forward pass. [Denoising RAM](docs/block-residency-and-chaining.md#host-ram-during-denoising) |
| **Tiled GPU attention & joint attention** | Default | Default (FP32) | FP32 single-block attention in scratch | Yes | Yes | Head-major Q/K and long-sequence tuning on SM 6.1 · [Attention](docs/block-residency-and-chaining.md#pascal-fp32-attention-tuning) |
| **Transformer weight quantization (single in/out + double MLP)** | Baseline | Compact checkpoint or sidecar (60 matrices) | Scratch single-block only | Yes | Yes | `iris-quantize --compact` · [Compact INT8](docs/quantization.md#compact-int8-checkpoint) |
| **Double-block attention projections (Q/K/V/out)** | BF16→FP32 | Optional INT8→FP32 in compact models | Not yet | Yes | Yes | `iris-quantize --compact-attention` adds 40 matrices · [Measurements](docs/quantization.md#int8-double-block-attention-weights) |
| **Qwen3 encoder — padding skip** | Default | Default | Same encoder | Yes | Yes | Saved 2.0–2.8 s · [Encoder](docs/encoder-and-vae.md#qwen3-padding-skip-and-exact-embedding-reuse) |
| **Qwen3 token lookup** | Mapped rows | Mapped rows | Same encoder | Yes | Yes | Default in mmap mode on original and packed encoders. [Memory measurements](docs/encoder-and-vae.md#mapped-token-lookup-and-packed-flux2-encoder) |
| **Qwen3 INT8 weights** | Optional | Optional | Independent | Yes | Yes | `pack_flux2_encoder.py --int8` quantizes the token table and 189 projections. Hybrid CUDA uses FP32 activations and GEMMs. [Encoder measurements](docs/encoder-and-vae.md#int8-qwen3-weights) |
| **CLI exact embeddings (`-e`)** | Supported | Supported | Used in scratch | Yes | — | Saved about 14 s in the apple run · [Encoder](docs/encoder-and-vae.md#qwen3-padding-skip-and-exact-embedding-reuse) |
| **TAEF2 output decoder** | Auto when installed | Auto when installed | Same selection | Yes | Yes | Final images and step previews share the decoder. Edits use the original encoder. [Selection and checks](docs/encoder-and-vae.md#taef2-integration) |
| **Original VAE — tiled 3×3 GPU convolutions** | Optional | Optional (FP32) | Same decoder | Yes | Yes | `--decoder original` or automatic fallback. `IRIS_CUDA_VAE=0` disables GPU decoding for both decoders. [VAE](docs/encoder-and-vae.md#tiled-fp32-vae-decode) |
| **Host RAM during decode** | Default | Default | Untested | Yes | Yes | Linux drops resident transformer pages after sampling. VAE scratch lasts one pass and RGB convolution uses 32 MiB tiles. [Measurements](docs/encoder-and-vae.md#host-ram-during-final-decode) |

## Current bottlenecks on the MX330 baseline

The hybrid engine keeps activations on CUDA within double blocks and across consecutive single blocks in both generation routes. The double blocks still return their state to the host. The 512×512 four-step end-to-end benchmark with four OpenBLAS threads averaged **119.23 s** in FP32 and **67.66 s** with the expanded INT8 sidecar. Denoising took **85.38 s** and **33.28 s**, respectively. Fresh prompt encoding averaged **16.4 s** in both modes. Decode averaged **11.3 s** in FP32 and **11.9 s** in INT8. [End-to-end benchmark](docs/mx330-baseline-and-setup.md#end-to-end-baseline-before-compact-checkpoints)

Chaining single blocks removes **2.67 GiB** of host–device activation transfers per 512×512 generation (saving **3.90 s** in denoising and **4.38 s** end-to-end across three monitored INT8 pairs). Extra reference tokens raise workspace requirements.

| Resource | Current status |
|---|---|
| **VRAM (2 GiB)** | At 512×512, FP32 peaked at **603 MiB** during denoising and over the full run. Expanded INT8 peaked at **439 MiB** during denoising and **599 MiB** over the full run, set by VAE decode. |
| **Transfers and staging** | The profile measured **5.46 s** of weight uploads per image. Host staging varied across fresh processes. Single-block chaining cut activation copy time by **1.17 s** and moved AdaLN and the gated residual from the CPU to CUDA. Those CPU operations took **3.13 s** in the profiled baseline. |
| **GPU compute** | Main speed limit. Earlier profiles measured **~24 s** of projection GEMMs before the layout changes. Later CUDA-event profiles measured **7.82 s** of tiled attention at 512×512 before Q/K packing, including **4.11 s** for QKᵀ and **2.72 s** for the value multiply. |
| **Host RAM / disk I/O** | Main usability limit on low-RAM laptops. The full 512×512 benchmark peaked at **10.63 GiB** RSS in FP32 and **7.93 GiB** with the expanded INT8 sidecar. The **4.15 GiB** compact INT8 transformer peaked at **7.92 GiB** RSS in a full run. Earlier saved-embedding `Q4_K` trials reached **6.34 GiB** with input-only `Q4_K` and **5.63 GiB** with both single-block projections in `Q4_K`. |

The [packed FLUX.2 encoder](docs/encoder-and-vae.md#mapped-token-lookup-and-packed-flux2-encoder)
brings the standalone INT8 model to 10.12 GiB. Reading only the requested
embedding rows lowered peak process RSS during prompt encoding from 7.93
to 5.79 GiB on the original shards. [INT8 Qwen3](docs/encoder-and-vae.md#int8-qwen3-weights)
brings the complete model to 7.22 GiB and encoder peak RSS to about
3.21 GiB. [INT8 double-block attention weights](docs/quantization.md#int8-double-block-attention-weights)
bring the complete model to 6.87 GiB. With this model, [releasing mapped
pages and bounding VAE scratch](docs/encoder-and-vae.md#host-ram-during-final-decode)
lowered peak process RSS from 7.36 to 5.46 GiB across two 512×512
one-step generations with a saved embedding. Denoising now sets the peak.
[Mapping the shared transformer weights](docs/block-residency-and-chaining.md#host-ram-during-denoising)
then lowered the four-step 512×512 saved-embedding peak from 5.46 to
4.47 GiB. Anonymous memory during denoising fell by 1,016 MiB. With a
fresh prompt, the four-step 512×512 test peaked at **4.50 GiB**.
Check system memory pressure and paging on a low-RAM machine before
estimating minimum system RAM.

## FLUX.2 Klein 4B model releases

Use two self-contained model directories with the same `iris -d` entry
point. [Iris Lite Quality v1](docs/quality.md) is the frozen comparison
baseline. The local packer produces the complete model, license, model
card and checksums. Verify a private Hub download before public release.
Keep sidecars for existing users while transitioning to standalone models.

| Model | Size | Recipe and status |
|---|---:|---|
| Iris Lite Quality v1 | 6.87 GiB | Compact INT8 Qwen3 and 100 INT8 transformer projections, including double-block attention. Original tokenizer and VAE. [Release checks](docs/quantization.md#iris-lite-quality-v1) |
| [Iris Lite Fast v1](docs/fast.md) | 6.87 GiB | One-step RDM with the Quality INT8 recipe. The CLI selects 512×512 and 48 text positions. [Shared installation](docs/fast.md#sharing-and-verification) adds 3.79 GiB alongside Quality. |

Keep lower-bit Small experiments as a future option for tighter RAM
budgets. [Q4_K single-block inputs](docs/quantization.md#small-trial-with-q4_k-single-block-inputs)
reached 6.18 GiB and 3.79 GiB peak RSS with saved embeddings. The
[4.93 GiB estimate](docs/quantization.md#iris-lite-small-size-estimates)
still needs speed and quality validation.

The [first calibrated candidate](docs/quantization.md#calibrated-q5_k-and-q6_k-mlp-weights)
reached an estimated 6.50 GiB. In the [shared-workspace benchmark](docs/quantization.md#shared-cuda-workspace-for-mixed-mlp-projections),
splitting the fused INT8 single-block input cost about 3.85 s in projection
time over four steps. Double-block gate/up timing was nearly unchanged.
With fused INT8 single blocks restored, the 6.48 GiB candidate and
INT8 averaged about 58 s on two fresh prompts each. Consistent
sub-minute four-step generation at 512×512 is a useful benchmark.
Treat 6–6.5 GiB as an initial estimate. The mixed prototype showed
instrument geometry problems on one seed. Releasing the extra encoder
mapping reduced peak RSS to 7.21 GiB in one check. Keep that change
in future trials and check quality on held-out examples. Investigate
recurring WSL timing gaps before attributing small speed differences
to kernels. [Qwen3 precision and timing](docs/encoder-and-vae.md#q6_k-gate-and-up-weights-in-qwen3)

## Topic documentation index

- [MX330 baseline, hardware setup, and step-count scaling](docs/mx330-baseline-and-setup.md)
- [Transformer attention, within-block residency, and across-block chaining](docs/block-residency-and-chaining.md)
- [Quantization experiments (INT8 sidecars, GGUF comparisons, Q4_K, VRAM weight caching)](docs/quantization.md)
- [Text encoder (Qwen3) and VAE decoder optimizations](docs/encoder-and-vae.md)
- [Integration results (8 GiB / 16 GiB) and historical upstream comparisons](docs/historical-comparisons.md) · [Historical Apple Silicon log](SPEED.md)
- [Chronological experiment index](BENCHMARKS.md)

## Discrete GPU memory and speed

- Measure how much VRAM can be used to retain weights across denoising steps (`make cuda`). The current policy chooses between full residency and streaming. Z-Image releases large matrices after each streamed block while keeping smaller normalization and modulation weights resident; compare partial retention budgets that leave space for activations, workspaces, and VAE decoding.
- Profile weight uploads before adding prefetch on discrete CUDA (`make cuda` already uses two reusable pinned host buffers). Measure host RAM cost alongside any speedup from overlapping next-block uploads on a transfer stream.
- Measure peak VAE memory at larger resolutions. Final GPU decode retries after releasing the transformer on OOM; a smaller VAE workspace could reduce evictions and transformer reload cost.
- Benchmark fresh processes and repeated images in a single process (repeated and changed prompts), separating filesystem cache effects from GPU time.
- When a 4 GiB GPU is available, compare streaming with full residency of a quantized FLUX.2 Klein 4B transformer during denoising, VAE decode, and repeated generations.

## Hybrid CUDA and CPU experiments

Use distilled FLUX.2 Klein 4B at four steps and 512×512 as the laptop baseline. Rerun FP32 and expanded INT8 on the same build with four OpenBLAS threads before comparing changes.

For laptop speed comparisons, warm the model cache and alternate baseline
and candidate runs. Record GPU clocks and temperatures, Windows CPU and
memory activity, and WSL swap I/O. Use CUDA events for kernel timings and
repeat pairs with host stalls before drawing wall-time conclusions.

- Benchmark transposed INT8 weights on the **double-block MLP projections**, including the cost to transpose streamed weights. Both single-block projections now use transposed INT8 weights at eligible shapes. [Fused input](docs/block-residency-and-chaining.md#transposed-int8-fused-input-weights) · [Output projection](docs/block-residency-and-chaining.md#transposed-int8-single-block-output-weights)
- **Mixed precision:** Compare the [planned models](#flux2-klein-4b-model-releases) with the [compact INT8 baseline](docs/quantization.md#compact-int8-checkpoint).
- **Preview generation:** Compare two- and three-step Small previews with four-step Quality at the same seed. Measure time to first image, peak RAM, composition and color. Also try showing a predicted clean latent during a Quality run so the user can continue without restarting.
- **Direct 4-bit (`Q4_K`) in the shared workspace:** The [input-only trial](docs/quantization.md#small-trial-with-q4_k-single-block-inputs) kept the 599 MiB whole-run peak. Test single-block outputs next and compare preview composition on more seeds. The [earlier input and output trial](docs/quantization.md#q4_k-placement-in-within-block-resident-single-blocks) used separate buffers and reached 693 MiB.
- **Offload cutoff:** Profile smaller projections separately when tuning offload cutoffs, including Intel Iris Plus / DirectML. Across-double-block chaining saved about **0.24–0.44 s** over four steps on the MX330 and remains a scratch experiment. [Double-block chaining](docs/block-residency-and-chaining.md#across-block-chaining--double-blocks)

### Faster modes that can change the image

| Technique | Likely benefit and image tradeoff |
|---|---|
| **Expand or mix quantization** | Keep sensitive matrices at higher precision while compressing large MLPs/encoders to INT8 or direct `Q4_K`. Compare image details as well as time, VRAM, and host RSS. [Quantization benchmarks](docs/quantization.md) · [DS4 quantization examples](https://github.com/antirez/ds4/blob/main/docs/MODELS.md) |
| **Fewer denoising steps** | [Two, three, and four steps](docs/mx330-baseline-and-setup.md#two-three-and-four-denoising-steps) saved **20.4%** wall time at 3 steps and **41.3%** at 2 steps across three expanded INT8 prompts at identical VRAM. Test alternate timestep grids and image editing across more seeds. |
| **Generate smaller and upscale** | Generate at 384×384 and upscale to 512×512 to reduce both transformer and VAE work. [Resolution benchmarks](docs/mx330-baseline-and-setup.md#resolution-and-thread-scaling-256256-and-384384) |
| **Reuse denoiser results across steps** | Cache-DiT approximates repeated block work (community Klein 4B example uses 20 steps with 4 warmup steps). Treat 4-step Klein separately vs. simply using fewer steps. [Cache-DiT](https://github.com/Jasonzzt/ComfyUI-CacheDiT) |
| **Shorter text conditioning for ordinary Klein** | After the RDM evaluation, compare 512, 256, 128 and 48 rows on Quality. First truncate copies of saved FP32 embeddings for prompts whose full chat templates fit, holding the seed and schedule fixed. Check composition, detail, prompt adherence and denoising time. Then measure fresh Qwen3 encoding separately for promising lengths. Test adaptive lengths and cache compatibility only if quality holds up. Removing contextualized padding changes attention, unlike the [lossless Qwen3 padding skip](docs/encoder-and-vae.md#qwen3-padding-skip-and-exact-embedding-reuse). |
| **Selective block skipping** | Skip individual blocks at selected timesteps, then compare the most promising combinations with simply reducing the step count at similar runtime. Check geometry, detail and prompt adherence. |

### Smaller models and distillation

1. **TAEF2 coverage.** [Automatic selection](docs/encoder-and-vae.md#taef2-integration) is implemented for FLUX.2. Check larger resolutions, intermediate predictions and repeated edits. Investigate GPU acceleration outside the hybrid CUDA build and smaller activation buffers when the workspace limit forces CPU decoding.
2. **One-step transformer.** [Fast v1](docs/fast.md) selects the RDM profile from transformer metadata. The [RDM evaluation](docs/mx330-baseline-and-setup.md#rdm-prompt-and-resolution-checks) measured 11.24 s median across four fresh prompts with TAEF2. Hands and object geometry remain unreliable. Two-step Quality tracked four-step compositions more closely in the [original comparison](docs/mx330-baseline-and-setup.md#one-step-klein-on-the-mx330). Broaden the 384×384 and 768×768 checks before recommending those sizes.
3. **TAEF2 encoder for edits.** Hold the decoder fixed and compare reference fidelity after encoding, one edit and repeated edits. Measure the input encoding cost separately. Decoder tests alone cannot establish editing quality.
4. **Intermediate decoder option.** If TAEF2 loses important texture or lettering, compare [Black Forest Labs' small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) on the same saved latents. It retains the original encoder.
5. **Smaller text encoder.** Investigate distilling Qwen3's three hidden-state outputs into a smaller network compatible with the 7,680-wide conditioning tensor. Measure fresh prompt latency, model size and image alignment. Cached prompts already bypass encoding.

## Validation

Use the smallest check that measures the change on the laptop. For lossless
encoder work, compare exported FP32 embeddings byte for byte. Reserve
additional full image comparisons for changes that affect image quality
or require end-to-end measurements.

Full-checkpoint FLUX.3 inference and runtime testing of Metal and ROCm remain open. Record the model, memory budget, and fallback behavior when those configurations can be tested.
