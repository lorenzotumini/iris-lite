# Integration results and historical upstream comparisons

This document records the 8 GiB / 16 GiB device CUDA integration results (2026-11-29) and the earlier upstream CUDA comparison (2026-10-31). For February 2026 Apple Silicon MPS measurements, see [SPEED.md](../SPEED.md).

- [Device CUDA integration on 8 GiB and 16 GiB GPUs (2026-11-29)](#device-cuda-integration-on-8-gib-and-16-gib-gpus-2026-11-29)
- [Historical upstream CUDA comparison (2026-10-31)](#historical-upstream-cuda-comparison-2026-10-31)

---

## Device CUDA integration on 8 GiB and 16 GiB GPUs (2026-11-29)

Iris Lite uses the upstream FLUX.3 and device backends (`make cuda`). Qwen3, FLUX.2, FLUX.3, and Z-Image check free device memory before loading large weight sets; when residency would leave less than 2 GiB free, they stream layers or blocks while keeping activations on the device (Metal retains its residency policy).

Z-Image uploads large BF16 matrices directly from the mapped checkpoint, expands one block at a time on CPU fallback, and can release the transformer to retry GPU VAE decoding after an allocation failure (reloading the transformer on the next image). Convolution and attention scratch shrink tile sizes on allocation failure.

Individual fresh-process runs at 1024×1024 (variable filesystem caching, sampled per-process VRAM):

| 1024×1024 workload | GPU | Denoising | Total reported | Peak VRAM |
|---|---|---:|---:|---:|
| FLUX.2 Klein 4B | RTX 5060 Ti 16 GiB | 3.14 s | 6.1 s | 13.35 GiB |
| Z-Image Turbo BF16 | RTX 5060 Ti 16 GiB | 11.04 s | 49.1 s | 12.38 GiB |
| FLUX.2 Klein 4B | Ampere, 8 GiB | 7.47 s | 10.7 s | 6.48 GiB |
| Z-Image Turbo BF16 | Ampere, 8 GiB | 44.23 s | 59.8 s | 6.28 GiB |

The 5060 Ti ran Z-Image resident and retried GPU VAE decode after releasing it; the 8 GiB GPU streamed Qwen3 and transformer weights on both models. Both CUDA builds and OpenBLAS passed all three FLUX.2 regressions, and a synthetic FLUX.3 transformer with reference conditioning gave identical GPU output with resident and streamed weights. Full-checkpoint FLUX.3 inference and ROCm/Metal runtime testing remain open.

---

## Historical upstream CUDA comparison (2026-10-31)

Recorded 2026-10-31, comparing this fork at `c08d239` against [antirez/iris.c at `ff97831`](https://github.com/antirez/iris.c/commit/ff97831) (2026-10-23).

### Method

Unmodified source snapshots exported with `git archive` to `/tmp`, built with CUDA `/opt/cuda`, GCC `-O3`, native `sm_86` (8 GiB Ampere) and `sm_120` (RTX 5060 Ti 16 GiB, PCIe Gen 4 ×8), OpenBLAS enabled. Prompt `"A red apple on a wooden table"`, seed 123, 4 FLUX.2 steps or 8 Z-Image steps, 512 and 1024 square, fresh processes (preliminary run + repeat; second-run values shown). Process VRAM sampled via `nvidia-smi` every 0.15–0.25 s.

### Source findings (at those commits)

- **Fork (`c08d239`):** Block-by-block mmap weight streaming (FLUX cache 1/5 VRAM capped at 1.5 GiB; Z-Image invalidates block weights after use); cuBLAS tiled attention (384 MiB score/prob cap); TF32 VAE conv with 128 MiB im2col tiles and residual spilling.
- **Upstream (`ff97831`):** Explicit `iris_dev.h` abstraction (CUDA/HIP/Metal); transformer/Qwen3 device loaders upload all weights (falling back to CPU on allocation failure); tensor-core FlashAttention-2 kernel (`head_dim=128`, noncausal, equal Q/KV heads); fused QK norm + RoPE; channels-last F32 activations + BF16 conv matrices (256 MiB im2col scratch); includes FLUX.3 and ROCm.

### RTX 5060 Ti results (native `sm_120`)

| Model | Size | Implementation | Wall time (s) | Denoising (s) | Peak process VRAM (GiB) | Outcome |
|---|---:|---|---:|---:|---:|---|
| flux2 | 512 | fork | 5.402 | 3.582 | 2.63 | completed |
| flux2 | 512 | upstream | 4.033 | 0.923 | 9.08 | completed |
| flux2 | 1024 | fork | 10.543 | 7.956 | 3.50 | completed |
| flux2 | 1024 | upstream | 6.620 | 3.171 | 13.35 | completed |
| zimage | 512 | fork | 30.847 | 15.406 | 1.38 | completed |
| zimage | 512 | upstream | 49.939 | 2.485 | 13.41 | completed |
| zimage | 1024 | fork | 34.487 | 31.818 | 3.10 | completed |
| zimage | 1024 | upstream | — | 11.136 | 12.27 | CPU VAE fallback |

Mean absolute RGB differences (fork vs. upstream): `flux2 512`: 5.479/255; `flux2 1024`: 2.241/255; `zimage 512`: 0.829/255. Both `sm_120` builds passed the 3 FLUX.2 regression tests.

### Earlier fork measurements (8 GiB Ampere)

Before integration, Z-Image Turbo BF16 at 1024×1024 and 8 Euler steps used 3.45 GiB peak board memory and took 37.05 s to denoise on the 8 GiB Ampere GPU. A separate ComfyUI comparison measured 26.20 s for the first complete workflow and 12.29 s for an in-process repeat reusing model objects and prompt embedding.

### Assessment

Upstream provided the stronger base for model coverage and full-residency GPU execution (`iris_dev.h`, FLUX.3, ROCm, FlashAttention), while the fork's bounded weight streaming, direct BF16 loading, and low-memory VAE handling made 8 GiB and lower-VRAM GPUs practical—which directly led to the integrated 2026-11-29 build above.
