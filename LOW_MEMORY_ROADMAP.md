# Iris Lite low-memory roadmap

Iris Lite aims to make image generation practical on laptops and desktops with
limited RAM or VRAM. The [benchmarks](BENCHMARKS.md) cover CPU OpenBLAS, hybrid offload on a 2 GiB NVIDIA laptop GPU, and device CUDA on 8 GiB and 16 GiB GPUs.

## Discrete GPU memory and speed

- Measure how much VRAM can be used to retain weights across denoising steps.
  The current policy chooses between full residency and streaming. Z-Image
  releases its large matrices after each streamed block while keeping smaller
  normalization and modulation weights resident. Compare partial retention
  budgets that still leave space for activations, workspaces and VAE decoding.
- Profile weight uploads before adding prefetch. CUDA already uses two reusable
  pinned host buffers to stage uploads. The experiment is to overlap the next
  block's upload with the current block's compute using a transfer stream and
  reusable device buffers. Measure the host RAM cost as well as the speedup.
- Measure peak VAE memory at larger resolutions. Final GPU decode already
  retries after releasing the transformer if it runs out of memory. A smaller
  VAE workspace could reduce evictions and the cost of reloading the transformer
  for the next image.
- Benchmark fresh processes and repeated images in a single process. Include
  repeated and changed prompts. Record model load, encoding, denoising, decode,
  peak host RAM and peak VRAM. Separate filesystem cache effects from GPU time.

## Hybrid CUDA and CPU experiments

Use distilled FLUX.2 Klein 4B at four steps and 512×512 as the laptop baseline. Rerun FP32 and expanded INT8 on the same build with four OpenBLAS threads before comparing changes. The [MX330 benchmark log](BENCHMARKS.md#mx330-laptop-benchmarks) records completed experiments and fallback behavior.

- Profile smaller projection shapes to tune the GPU offload cutoff. Treat the mixed DirectML results as a starting point for evaluating different kernels or more capable integrated GPUs.
- Measure whether eligible INT8 transformer weights can replace their BF16 copies on disk while preserving a usable fallback.

### Same model and sampling schedule

These techniques aim to preserve the computation. Changes in floating-point operation order can still affect rounding.

| Technique | Likely benefit and what to test |
|---|---|
| **Reduce Qwen3 padding work** | Profile short and long prompts. The encoder already stops at the last layer FLUX.2 reads, but it still processes 512 positions for short prompts. Check whether padded positions can be computed more cheaply while preserving the embeddings the denoiser receives. Dropping positions from the denoiser would be a separate, approximate experiment. [Encoder source](iris_qwen3.c) |
| **Reuse prompt embeddings across seeds** | Skip the entire text encoding stage after the first image when the prompt and encoder settings match. Test exact reuse through the existing embeddings input (`-e`) before extending caching across runs. The interactive CLI already has a single-entry 4-bit cache. This is most useful for repeated prompts. [Iris usage](README.md) · [DS4 serving guide](https://github.com/antirez/ds4/blob/main/docs/SERVING.md) |
| **Keep Qwen3 intermediates on the GPU** | Profile weight loading, projections and causal attention first. If handoffs are costly, stream weights while retaining the hidden state across operations, an approach that helped upstream Metal. Smaller projections can still use the CPU when a GPU call would cost more. [Historical speed log](SPEED.md) |
| **Chain VAE operations** | Keep the intermediate feature maps of one expensive residual block in VRAM through normalization, activation, both convolutions and the residual add. Large convolutions already run on the GPU. Measure both isolated decoder time and end-to-end impact. [VAE benchmark](BENCHMARKS.md#tiled-fp32-vae-decode-on-the-mx330) |
| **Prefetch the next projection's weights** | Try overlapping the upload of the next matrix with the current matrix multiply. Measure actual overlap and additional VRAM. Double-buffering chunks within one projection and retaining BF16 weights across steps both failed to improve full generation on the MX330 laptop. Double-block FP32 MLP chaining saved only 1–2 s, so give further small offloads low priority unless a new profile shows a hotspot. [MX330 benchmark notes](BENCHMARKS.md#mx330-laptop-benchmarks) |

### Faster modes that can change the image

| Technique | Likely benefit and image tradeoff |
|---|---|
| **Two or three denoising steps** | Skip one or two entire transformer passes. Test first because the CLI already supports it. Compare against the native four-step schedule across prompts that include small text, fine texture and composition. Fewer steps can change all three. Test any alternate timestep schedule as a separate variable. [Iris sampling options](README.md) · [Black Forest Labs demo](https://huggingface.co/spaces/black-forest-labs/FLUX.2-klein-4B/blob/main/app.py) |
| **Expand or mix quantization** | Use the existing expanded INT8 sidecar as the baseline. Test more eligible transformer projections or Qwen3 separately, then consider keeping sensitive matrices at higher precision while compressing large MLPs further. Lower-bit weights save transfer bytes. A suitable Pascal kernel is needed for additional arithmetic savings. Compare image details as well as time and memory. [INT8 benchmarks](BENCHMARKS.md#int8-single-block-projections-on-the-mx330) · [DS4 quantization examples](https://github.com/antirez/ds4/blob/main/docs/MODELS.md) |
| **Compare community GGUF and low-bit runtimes** | Run `stable-diffusion.cpp` with Klein Q6_K or Q4_K on the MX330 laptop and compare it with Iris Lite INT8. Compare BF16 across engines where feasible to help isolate the engine effect. Community Nunchaku INT4 and FP4 variants are also references for precision choices. Treat their speed as hardware-specific until a Pascal-compatible path is measured. [stable-diffusion.cpp FLUX.2 guide](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/flux2.md) · [Klein GGUF comparisons](https://huggingface.co/moonbox-dev/FLUX.2-klein-4B-GGUF) · [Community Nunchaku checkpoint](https://huggingface.co/tonera/FLUX.2-klein-4B-Nunchaku) |
| **Reuse denoiser results across steps** | Cache-DiT approximates some repeated block work while retaining the sampling schedule. The published community Klein 4B example uses 20 steps with four warm-up steps. Treat four-step Klein as a separate experiment and compare against simply using fewer steps. DS4's LLM prefix cache does not directly apply because the image latent changes at each step. [Cache-DiT benchmark](https://github.com/Jasonzzt/ComfyUI-CacheDiT) |
| **Generate smaller and upscale** | Generate at 384×384 and upscale to 512×512. This reduces both transformer and decoder work. Compare fine text, textures and edges with native 512×512 output. [Resolution benchmarks](BENCHMARKS.md#mx330-denoising-profile-at-256-and-384-pixels) |
| **Try TAEF2 for previews** | Decode an existing latent with the community tiny autoencoder and compare with the standard VAE. This is most useful for previews or CPU-only runs. The decoder changes the final pixels and leaves denoising time alone. [TAEF2 model card](https://huggingface.co/madebyollin/taef2) |

The [first Qwen3 experiments](BENCHMARKS.md#qwen3-padding-and-exact-embedding-reuse-on-the-mx330) measured 2.0–2.8 s median paired encoder savings from skipping masked keys and values, with identical embeddings on both prompts. Reusing the 15 MiB FP32 embedding file skipped about 14 s of Qwen3 loading and encoding in the apple run and reproduced the PNG byte for byte. The padding changes live in scratch prototypes.

**Remaining experiments with the same model and schedule.** Break down Qwen3 projection time into compute and transfers, then measure the case for keeping intermediates on the GPU. Benchmark a chained VAE residual block and projection prefetch with the same four-step baseline.

**Faster-mode experiments.** Run the external GGUF comparison and compare two and three steps with the four-step FP32 and expanded INT8 paths. Record stage times, peak RAM and VRAM, and image differences.

## Validation

Full-checkpoint FLUX.3 inference and runtime testing of Metal and ROCm remain open. Record the model, memory budget and fallback behavior when those configurations can be tested.
