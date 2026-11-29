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

- Use the 256×256 FLUX.2 Klein 4B workload to establish a CPU OpenBLAS baseline
  and compare transfer-inclusive matrix operations on an older 2 GiB discrete
  GPU. The current CUDA path uses BF16 kernels. An older GPU may need a separate
  FP32 path and a smaller workspace. Measure before committing to a full port.
- Evaluate integrated graphics on a machine with shared system memory, using the
  same workload and CPU baseline. Vulkan compute is a candidate. Measure
  end-to-end time and host memory pressure before deciding whether to add a
  backend.
