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
- When a 4 GiB GPU is available, compare streaming with full residence of
  a quantized FLUX.2 Klein 4B transformer. Measure available VRAM during
  denoising and VAE decode and check repeated images for weight reloads.

## Hybrid CUDA and CPU experiments

Use distilled FLUX.2 Klein 4B at four steps and 512×512 as the laptop baseline. Rerun FP32 and expanded INT8 on the same build with four OpenBLAS threads before comparing changes. The [MX330 benchmark log](BENCHMARKS.md#mx330-laptop-benchmarks) records completed experiments and fallback behavior.

- Profile smaller projection shapes to tune the GPU offload cutoff. Treat the mixed DirectML results as a starting point for evaluating different kernels or more capable integrated GPUs.
- Prototype a compact transformer checkpoint that uses the existing INT8
  tensors as the weight source for those projections. Tensor payloads
  suggest 4.15 GiB for FLUX.2 Klein 4B, compared with 7.22 GiB in BF16.
  Verify GPU output parity, CPU fallback, and fresh-process peak RSS.
- Expand quantization to double-block attention projections and Qwen3 in
  separate experiments. Prioritize host RAM and disk footprint, especially
  when the quantized weights can replace the original copies. Measure
  embedding or image quality, peak process RSS, and phase timings.

### Same model and sampling schedule

The results below cover the completed experiments. Changes in floating-point operation order can affect rounding.

The [first Qwen3 experiments](BENCHMARKS.md#qwen3-padding-and-exact-embedding-reuse-on-the-mx330) measured 2.0–2.8 s median paired encoder savings from skipping masked keys and values, with identical embeddings on both prompts. The CPU attention path used by the hybrid build now skips those rows. [Exact FP32 embedding export and reuse](README.md#reusing-exact-prompt-embeddings) skipped about 14 s of Qwen3 loading and encoding in the apple run and reproduced the PNG byte for byte.

The [Qwen3 projection profile](BENCHMARKS.md#qwen3-projection-profile-on-the-mx330) measured 3.66 s of GPU GEMMs and 1.71 s of weight uploads per encode. Chaining the MLP would remove about 0.64 s of activation transfers, so keep separate projections on the MX330.

[Prefetching the next single-block projection](BENCHMARKS.md#prefetching-the-next-single-block-projection-on-the-mx330) overlapped a 72 MiB weight copy with the input GEMM but saved only 1.57 s in one paired 512×512 run. Keep the existing chunked upload for this path.

[Chaining the two same-channel VAE blocks at 512×512](BENCHMARKS.md#chained-fp32-vae-residual-blocks-on-the-mx330) saved 0.43 s across the blocks and 0.63 s for the full decoder in the median paired test. Keep separate convolution offload for this workload.

### Faster modes that can change the image

| Technique | Likely benefit and image tradeoff |
|---|---|
| **Expand or mix quantization** | Use the existing expanded INT8 sidecar as the baseline. Test more eligible transformer projections or Qwen3 separately, then consider keeping sensitive matrices at higher precision while compressing large MLPs further. Lower-bit weights save transfer bytes. A suitable Pascal kernel is needed for additional arithmetic savings. Compare image details as well as time and memory. [INT8 benchmarks](BENCHMARKS.md#int8-single-block-projections-on-the-mx330) · [DS4 quantization examples](https://github.com/antirez/ds4/blob/main/docs/MODELS.md) |
| **Compare community GGUF and low-bit runtimes** | Run `stable-diffusion.cpp` with Klein Q6_K or Q4_K on the MX330 laptop and compare it with Iris Lite INT8. Compare BF16 across engines where feasible to help isolate the engine effect. Community Nunchaku INT4 and FP4 variants are also references for precision choices. Treat their speed as hardware-specific until a Pascal-compatible path is measured. [stable-diffusion.cpp FLUX.2 guide](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/flux2.md) · [Klein GGUF comparisons](https://huggingface.co/moonbox-dev/FLUX.2-klein-4B-GGUF) · [Community Nunchaku checkpoint](https://huggingface.co/tonera/FLUX.2-klein-4B-Nunchaku) |
| **Reuse denoiser results across steps** | Cache-DiT approximates some repeated block work while retaining the sampling schedule. The published community Klein 4B example uses 20 steps with four warm-up steps. Treat four-step Klein as a separate experiment and compare against simply using fewer steps. DS4's LLM prefix cache does not directly apply because the image latent changes at each step. [Cache-DiT benchmark](https://github.com/Jasonzzt/ComfyUI-CacheDiT) |
| **Generate smaller and upscale** | Generate at 384×384 and upscale to 512×512. This reduces both transformer and decoder work. Compare fine text, textures and edges with native 512×512 output. [Resolution benchmarks](BENCHMARKS.md#mx330-denoising-profile-at-256-and-384-pixels) |
| **Try TAEF2 for previews** | Decode an existing latent with the community tiny autoencoder and compare with the standard VAE. This is most useful for previews or CPU-only runs. The decoder changes the final pixels and leaves denoising time alone. [TAEF2 model card](https://huggingface.co/madebyollin/taef2) |

[Fewer denoising steps](BENCHMARKS.md#two-three-and-four-denoising-steps-on-the-mx330) saved 20% at three steps and 41% at two across three expanded INT8 prompts, with the same sampled GPU peak. Three steps is a candidate for faster generation and two for previews. Broader quality testing would use more seeds and include image editing. Test alternate timestep grids as a separate variable.

[The four-step GGUF comparison](BENCHMARKS.md#four-step-flux2-gguf-on-the-mx330) measured 18% lower wall time with Q6_K and 25% with Q4_K_M over two prompts, with about 1.9× Iris Lite’s sampled VRAM. A tighter managed budget forced CPU prompt encoding to complete and made the tested configuration slower than Iris Lite.

Raising the sd.cpp GPU budget with disk-backed Q4_K_M weights moved denoising from 40.19 s to 41.18 s. Requesting CUDA parameter residency saved 3.30 s of denoising at the same peak denoising VRAM. In Iris Lite, retaining the existing INT8 weights used up to 878 MiB more denoising VRAM and saved at most 0.55 s on average. With matching BF16 weights, denoising took 98.36 s in Iris Lite and 95.43 s in sd.cpp. These results favor testing lower-bit projection kernels before spending more VRAM on weight residency. [Fixed-precision VRAM controls](BENCHMARKS.md#fixed-precision-vram-controls-on-the-mx330)

Direct Q4_K reduced wall time by 10.4% and sampled peak VRAM by 22 MiB for one full-size MLP projection on Pascal. SwiGLU output error against FP32 rose from 5.71% with the existing INT8 path to 10.27%. Unpacking 4-bit groups to INT8 gave a smaller gain and higher error. If testing mixed precision in whole generations, start with a small subset of MLP layers and measure the complete fused block and image quality before widening coverage. [Full-size 4-bit MLP projection](BENCHMARKS.md#full-size-4-bit-mlp-projection-on-the-mx330)

Chaining the INT8 single-block input projection and SwiGLU saved 4.05 s of denoising on average across three paired 512×512 runs. Peak whole-run VRAM was 599 MiB in both modes. This remains the fallback when the full resident block is unavailable. GPU rounding can change same-seed image details, and `IRIS_CUDA_SINGLE_BLOCK=0` selects separate operations with CPU SwiGLU. [Chained INT8 single-block SwiGLU](BENCHMARKS.md#chained-int8-single-block-swiglu-on-the-mx330)

Keeping the full single block's activations on CUDA saved 12.00 s of denoising across two repeated INT8 bookshop pairs. A control with INT8 input and BF16-weight output projections saved 11.68 s in one pair. Both controls stayed at 599 MiB peak whole-run VRAM. The resident schedule is the default when both INT8 projections are present and the workspace fits. The FP32 and INT8 blocks share their CUDA attention stage. [GPU-resident quantized single blocks](BENCHMARKS.md#gpu-resident-quantized-single-blocks-on-the-mx330)

Keeping both streams of each double block on CUDA saved 7.48 s of denoising on average across three paired 512×512 runs with resident single blocks already enabled. The prototype used 201.60 MiB of block workspace and reached the same 599 MiB whole-run peak as the baseline. The CUDA hybrid build enables the schedule when it has BF16 attention weights, expanded INT8 MLP weights, and enough workspace. [GPU-resident double blocks](BENCHMARKS.md#gpu-resident-double-blocks-on-the-mx330)

Input-only Q4_K reduced peak host RSS by about 1.57 GiB and shortened denoising by 2.23–2.94 s in two prompts using the resident single-block schedule. Wall times were about the same as resident INT8. Quantizing the output as well raised peak VRAM to 693 MiB with the scratch adapter and took longer to denoise in the bookshop run. Evaluate a lower-bit projection with shared workspace and a wider prompt set before choosing a mixed-precision profile. [Q4_K placement in GPU-resident single blocks](BENCHMARKS.md#q4_k-placement-in-gpu-resident-single-blocks-on-the-mx330)

### Current bottlenecks on the MX330 baseline

The hybrid engine now keeps activations on the GPU across consecutive
single blocks when the workspace fits. FP32 and eligible INT8 models use
the same scheduler for text-to-image and reference-image generation.
Keeping the state between blocks removes 2.67 GiB of activation
transfers per 512×512 text-to-image generation at four steps. Three
monitored INT8 pairs saved 3.90 s in denoising and 4.38 s end to end on
average with saved embeddings. Extra reference tokens raise workspace
requirements. Double blocks keep their activations on the GPU within
each block.
[Integrated CUDA schedule](BENCHMARKS.md#default-cuda-single-block-chaining-for-text-and-reference-images)

| Resource | Current status |
|---|---|
| **VRAM (2 GiB)** | The INT8 baseline reached 421 MiB during denoising and 599 MiB across the whole run. Chaining the single blocks used 439 MiB during denoising with the same whole-run peak. |
| **Transfers and staging** | Resident block profiles measured 5.46 s of weight uploads per image. Host weight staging varied substantially across fresh processes. Removing the single-block state round trips cut measured activation copy time by 1.17 s. |
| **GPU compute** | Resident block profiles measured about 24 s of projection GEMMs and 7.8 s of tiled attention. Single-block INT8 GEMMs alone accounted for about 18 s. |
| **Host RAM / disk I/O** | Main usability limit on low-RAM laptops (7.73 GiB peak RSS with BF16 + INT8 sidecar; 6.34 GiB with input-only Q4_K). |

The remaining quantization targets are the unquantized double-block attention projections, the Qwen3 text encoder, and replacing BF16 weights on disk instead of keeping a separate sidecar.

## Validation

Full-checkpoint FLUX.3 inference and runtime testing of Metal and ROCm remain open. Record the model, memory budget and fallback behavior when those configurations can be tested.
