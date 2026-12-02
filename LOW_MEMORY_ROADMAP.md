# Iris Lite low-memory roadmap

Iris Lite aims to make image generation practical on laptops and desktops with
limited RAM or VRAM. The current baseline covers 8 GiB and 16 GiB NVIDIA GPUs
and CPU OpenBLAS. The [integration benchmarks](CUDA_UPSTREAM_COMPARISON.md#integration-on-2026-11-29)
record the tested configurations and remaining validation gaps.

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

## Laptop experiments

- The [Jarvis baseline](LAPTOP_BENCHMARKS.md) measures the laptop's 2 GiB MX330,
  Intel Iris Plus, and CPU OpenBLAS on three FLUX.2 and Qwen3 projections.
  The first WSL build offloads large BF16 projections and widens weights to
  FP32 on the MX330. Measure smaller matrices to tune its cutoff.
- The [full-image baseline](LAPTOP_BENCHMARKS.md#full-image-results-on-jarvis)
  shows a 39–42% wall-time reduction at 256×256. The
  [384×384 profile](LAPTOP_BENCHMARKS.md#mx330-denoising-profile-at-256-and-384-pixels)
  measured 136 s wall time and 531 MiB of sampled GPU memory with four
  OpenBLAS threads. Use four threads for the next Jarvis baseline.
  [Double-buffered weight staging](LAPTOP_BENCHMARKS.md#double-buffered-weight-upload-on-the-mx330)
  saved about 2.5 s across the two single-block projections with no
  full-image speedup in four timed runs. The
  [tiled FP32 attention path](LAPTOP_BENCHMARKS.md#tiled-fp32-attention-on-the-mx330)
  cut average denoising time by 20% at 384×384 with the same sampled
  GPU memory peak. [Joint attention offload](LAPTOP_BENCHMARKS.md#tiled-fp32-joint-attention-on-the-mx330)
  reduced the 512×512 joint-attention stage from 10.9–20.8 s to about
  2.1 s, with the same 599 MiB sampled GPU peak.
- [Tiled VAE decoder convolutions](LAPTOP_BENCHMARKS.md#tiled-fp32-vae-decode-on-the-mx330)
  reduced isolated 512×512 decode time from about 29 s to 9 s.
- [BF16 projection caching](LAPTOP_BENCHMARKS.md#bf16-projection-weight-caching-on-the-mx330)
  skipped up to 2.48 GiB of weight uploads in the four-step 512×512 run
  and raised peak sampled GPU memory from 599 MiB to 1,429 MiB.
  Full generation still took 139–140 s with caching versus 137–138 s
  without it. Keep per-projection uploads on the MX330.
- [Chained FP32 double-block MLPs](LAPTOP_BENCHMARKS.md#chained-fp32-double-block-mlps-on-the-mx330)
  removed intermediate transfers but saved 1.2–1.8 s end to end at
  512×512. The tested PNGs differed by at most one RGB level. Keep
  the separate-projection path.
- [Keeping FP32 single-block activations on the MX330](LAPTOP_BENCHMARKS.md#fp32-single-block-activations-on-the-mx330)
  reduced median block latency from 900 to 746 ms. Two paired 512×512
  runs saved 11.62 s and 21.59 s, with a 655 MiB peak in both.
  The CUDA offload build enables this path by default when the block
  fits its workspace. A 580 MiB cap selected separate operations and
  reproduced the previous apple image byte for byte.
- [INT8 single-block projections](LAPTOP_BENCHMARKS.md#int8-single-block-projections-on-the-mx330)
  reduced average 512×512 generation time from 141 s to 108 s across
  three paired prompts, with a 599 MiB sampled GPU peak in both modes.
  The opt-in sidecar is tied to the local BF16 transformer files and
  changes some image details. Extending INT8 to
  [double-block MLPs](LAPTOP_BENCHMARKS.md#int8-double-block-mlp-projections-on-the-mx330)
  reduced average wall time from 102 s to 93 s across two paired prompts.
  Measure Qwen3 separately, especially with short prompts. For a smaller
  checkpoint, test storing eligible transformer weights in INT8 in
  place of their BF16 copies.
- The older Intel iGPU produced mixed DirectML FP32 results. Explore other
  kernels or more capable integrated GPUs if they can improve end-to-end
  generation under memory pressure.
