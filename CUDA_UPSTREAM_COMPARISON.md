# CUDA upstream comparison and integration notes

Recorded 2026-10-31. Compared this fork at `c08d239` against
[antirez/iris.c at `ff97831`](https://github.com/antirez/iris.c/commit/ff97831)
(upstream commit dated 2026-10-23). These are historical measurements, not a
claim about later upstream versions.

## Decision to revisit

Use upstream as the long-term integration base, preserving this fork's direct
BF16 loading, bounded weight streaming, and VAE memory handling. Upstream is
faster when the pipeline fits, but the fork remains useful even on the 16 GB
RTX 5060 Ti: upstream selected CPU VAE decoding for Z-Image at 1024 square.
No backend integration was implemented during this comparison.

## Method

Unmodified source snapshots exported with git archive to /tmp, leaving the repository and its existing binary unchanged. CUDA toolkit /opt/cuda, GCC, -O3, native GPU targets sm_86 (8 GiB Ampere) and sm_120 (5060 Ti). Both builds enable OpenBLAS. Fork retains its normal --use_fast_math CUDA flag; upstream retains its normal flags. Each implementation runs sequentially, each image in a fresh process, one preliminary run and one repeat. Same local model weights, prompt "A red apple on a wooden table", seed 123, 4 FLUX.2 steps or 8 Z-Image steps, at 512 and 1024 square. Default mmap behavior. No model downloads.

GPU 0 was an Ampere GPU with 8192 MiB that also drove the desktop. About 794 MiB was occupied initially.
GPU 1: RTX 5060 Ti, 16311 MiB, essentially idle initially. Observed PCIe link under load: Gen 4 x8. After the user clarified the preferred GPU, all remaining measurements used GPU 1 exclusively; the primary comparison table below is only GPU 1.

Elapsed wall time includes process startup through output saving. Memory is sampled process VRAM via nvidia-smi approximately every 0.15-0.25 seconds, so short-lived peaks can be missed. Logs also record internal stage times. Repeat means fresh-process repeat, not persistent interactive inference; filesystem caching is not guaranteed, particularly for Z-Image. Runs selecting CPU fallback are terminated at the diagnostic; this does not imply upstream cannot complete on CPU, and their partial elapsed time is not a performance result.

The local Z-Image BF16 variant uses diffusion_pytorch_model.safetensors.index.bf16.json. Upstream expects the standard index filename. A temporary directory links to the same weights and exposes the index under that name; no weights or source code are changed. GPU-specific launch wrappers select the native binary and the temporary layout where needed.

## Source findings

- Fork: block-by-block mmap weight streaming; FLUX cache budget one fifth of VRAM capped at 1.5 GiB; Z-Image invalidates block weights after use. Useful when a transformer exceeds VRAM, but repeatedly transfers weights over PCIe and does not automatically use all available VRAM for residency.
- Upstream: explicit iris_dev.h abstraction with CUDA/HIP and Metal implementations. Models own their device weight buffers, avoiding the fork's host-pointer-keyed weight-cache lifetime constraints and reuse of iris_metal names for CUDA operations.
- Upstream FLUX.2, FLUX.3, and Z-Image transformer device loaders attempt to upload all transformer weights. Allocation failure selects CPU inference. Qwen3 can also select CPU after device allocation failure.
- Upstream has a CUDA tensor-core FlashAttention-2 style forward kernel for head dimension 128, equal query/KV head counts and noncausal attention; other cases use cuBLAS tiled attention. The fork normally uses cuBLAS attention, bounding scores/probabilities to 384 MiB, with separate custom fallback kernels. Both remain quadratic in attention compute; FlashAttention reduces score-matrix traffic and workspace, not the mathematical complexity of attention.
- Upstream fuses per-head normalization with RoPE and uses pinned host staging buffers for uploads. The staging buffers overlap CPU packing and DMA; this is distinct from asynchronously prefetching next-block weights while computing the current block, which neither implementation provides as a general low-VRAM inference strategy.
- Fork uses cudaMallocAsync/cudaFreeAsync where available, with a fallback. Upstream uses ordinary device allocations and synchronizes on free, but keeps reusable model workspaces and weights, limiting allocations during steady-state inference.
- Fork VAE uses TF32 convolution, bounded 128 MiB im2col tiles, fused upsample-convolution, and pressure-triggered residual spilling. Upstream uses channels-last f32 activations and BF16 convolution matrices with f32 accumulation, bounded 256 MiB im2col scratch, and explicit upsampling. These numerical and layout differences require image validation; timing alone does not establish image quality.
- Upstream includes FLUX.3, ROCm, new tokenizer corrections and other model fixes absent from this fork. FLUX.3 is not a common-model performance comparison because the fork does not implement it.

## Interpretation limits

This is a small practical comparison on two specific cards, with one repeat per case, not a statistical benchmark suite. Different commits include tokenizer/model changes, and different kernels use different numerical precision. Images need not match pixel-for-pixel. A single prompt cannot rank image quality. Denoising includes weight transfers in the fork, so a speedup for upstream cannot be attributed solely to FlashAttention without profiling or controlled kernel swaps.

## RTX 5060 Ti results (native sm_120)

Process wall time includes startup, model loading, encoding, denoising, decode, saving and process teardown; denoising comes from the program timer. Process VRAM is sampled peak, not whole-board usage. Second-run values are shown where completed.

| Model | Size | Implementation | Wall time (s) | Denoising (s) | Peak process VRAM (GiB) | Outcome |
|---|---:|---|---:|---:|---:|---|
| flux2 | 512 | fork | 5.402 | 3.582 | 2.63 | completed |
| flux2 | 512 | upstream | 4.033 | 0.923 | 9.08 | completed |
| flux2 | 1024 | fork | 10.543 | 7.956 | 3.50 | completed |
| flux2 | 1024 | upstream | 6.620 | 3.171 | 13.35 | completed |
| zimage | 512 | fork | 30.847 | 15.406 | 1.38 | completed |
| zimage | 512 | upstream | 49.939 | 2.485 | 13.41 | completed |
| zimage | 1024 | fork | 34.487 | 31.818 | 3.10 | completed |
| zimage | 1024 | upstream | — | 11.136 | 12.27 | CPU fallback: Decoding image...VAE: GPU decode failed, using the CPU |

## Output comparison

- flux2 512: mean absolute RGB difference 5.479 on the 0–255 scale. This measures similarity, not perceptual quality.
- flux2 1024: mean absolute RGB difference 2.241 on the 0–255 scale. This measures similarity, not perceptual quality.
- zimage 512: mean absolute RGB difference 0.829 on the 0–255 scale. This measures similarity, not perceptual quality.

## Source references

Inspect these at the measured commits before porting changes:

| Responsibility | Fork | Upstream |
|---|---|---|
| Backend API and ownership | `iris_cuda.h`, `iris_cuda.cu` (Metal-compatible names and pointer cache) | [`iris_dev.h`](https://github.com/antirez/iris.c/blob/ff97831/iris_dev.h), [`iris_cuda.cu`](https://github.com/antirez/iris.c/blob/ff97831/iris_cuda.cu) |
| FLUX weight residency | `iris_cuda_release_streaming_weight`, `iris_cuda_clear_streaming_weights` | `dev_load_flux` in [`iris_transformer_flux.c`](https://github.com/antirez/iris.c/blob/ff97831/iris_transformer_flux.c) |
| Z-Image BF16 loading and streaming | `iris_transformer_zimage.c` | `zi_transformer_load_safetensors`, `zi_dev_load` in [`iris_transformer_zimage.c`](https://github.com/antirez/iris.c/blob/ff97831/iris_transformer_zimage.c) |
| Text encoder GPU memory | `qwen3_forward_gpu` in `iris_qwen3.c` | `qwen3_dev_prepare`, `qwen3_forward_dev` in [`iris_qwen3.c`](https://github.com/antirez/iris.c/blob/ff97831/iris_qwen3.c) |
| VAE peak memory and convolution | `iris_vae.c`, `iris_cuda.cu`, `iris_cuda_kernels.cu` | `vae_decode_dev`, `vdev_resblock` in [`iris_vae.c`](https://github.com/antirez/iris.c/blob/ff97831/iris_vae.c) |

## Reproduction details

Native 5060 Ti build commands, each run in its own source snapshot:

```sh
# Fork c08d239
make cuda NVCC=/opt/cuda/bin/nvcc CUDA_PATH=/opt/cuda CUDA_ARCH=sm_120

# Upstream ff97831
make cuda NVCC=/opt/cuda/bin/nvcc CUDA_HOME=/opt/cuda GPU_ARCH=sm_120 OPENBLAS=1
```

The model directories used were:

- `/mnt/shared/AI/models/iris/flux-klein-4b`
- `/mnt/shared/AI/models/iris/zimage-turbo-bf16`

The upstream Z-Image directory was a temporary symlink view exposing the BF16
index under `transformer/diffusion_pytorch_model.safetensors.index.json`.
The index contents and referenced shard files were identical. Do not rename
or modify the original weights to repeat this test.

For each build, run twice sequentially, selecting the 5060 Ti explicitly:

```sh
# Confirm GPU enumeration before choosing an index; a GPU UUID is also accepted.
nvidia-smi --query-gpu=index,name,uuid --format=csv
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=8 ./iris \
  -d /mnt/shared/AI/models/iris/flux-klein-4b \
  -p "A red apple on a wooden table" --seed 123 --steps 4 \
  -W 512 -H 512 -o /tmp/iris-comparison.png -v
```

Repeat at 1024 square. For Z-Image, select the BF16 model directory (the
standard-layout view for upstream) and use `--steps 8`. The binaries reported
OpenBLAS configured for 16 threads despite the environment setting above.
Measure process wall time separately from the program's stage timers. Sample
`nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits`
and filter by the inference PID for process VRAM.

Original logs, images, build snapshots, JSON results, and the benchmark harness
were left in `/tmp/iris-cuda-compare.6jWuxV/`. That directory is temporary and
may disappear; this file preserves the findings independently of it.

## Validation

Both native sm_120 builds passed their existing `make test` FLUX suites on the RTX 5060 Ti: 3 passed, 0 failed each (64x64 txt2img, 512x512 txt2img, 256x256 img2img). Optional Z-Image and FLUX.3 suites were not auto-detected in the temporary build directories. Z-Image was exercised by the separate benchmark runs above. No FLUX.3 inference was tested. The comparison used isolated snapshots and did not modify the implementation in this repository.

## Assessment

Upstream is the stronger foundation for model coverage and GPU execution when weights and workspaces fit: FLUX.3, ROCm, explicit device APIs, resident weights, fused normalization/RoPE and FlashAttention. The fork remains valuable for direct BF16 loading, bounded weight streaming and VAE memory management. On the 16 GB 5060 Ti, upstream won FLUX.2 wall time and common-model denoising, but lost Z-Image one-shot wall time at 512 due to loading and selected CPU VAE decoding at 1024. The 1024 upstream fallback run was stopped immediately, so no complete end-to-end latency is reported for it.

A practical consolidation would use upstream as the base and port the fork's low-memory loading, streaming and VAE improvements. A resident path when the complete pipeline fits, with a budgeted offload path otherwise, would combine the advantages. Persistent-process latency was not measured here; the expectation that it amortizes upstream's loading cost is an inference from retained model state.

## Implementation work to resume

1. Create a separate integration branch from upstream and preserve the measured
   fork commit for reference. Adapt useful behavior to `iris_dev.h` instead of
   carrying both CUDA implementations forward unchanged.
2. Port direct BF16 Z-Image loading, including variant-index discovery and
   mmap-backed matrix access. Avoid expanding the whole checkpoint to FP32
   host weights and then converting it back to BF16 for upload. Keep support
   for the official FP32 checkpoint.
3. Budget VRAM for the complete pipeline: transformer weights, activations,
   attention/convolution scratch, and VAE decode. The observed upstream
   1024 Z-Image failure occurred during GPU VAE decode after successful
   denoising. Profile allocations to confirm which buffers dominate; then
   evict/release transformer buffers before decode or use bounded VAE
   workspaces. Preserve interactive reload behavior deliberately.
4. Support full residency when it fits and bounded block streaming otherwise.
   Replace the fork's fixed 1.5 GiB FLUX retention ceiling with a measured,
   configurable/adaptive budget. Add a Z-Image retention policy; its current
   path invalidates each block after use. Include Qwen3 in the memory policy.
5. Retain upstream FlashAttention and fused normalization/RoPE while evaluating
   the fork's fused upsample-convolution and residual spilling. Validate
   numerical output for the differing BF16/TF32 convolution paths.
6. Once the baseline is correct, profile transfer stalls. Evaluate pinned
   staging and next-block prefetch with a separate transfer stream and two
   reusable weight arenas. See [CUDA_OPTIMIZATION_NOTES.md](CUDA_OPTIMIZATION_NOTES.md)
   for the earlier optimization candidates.
7. Re-run `make test` on both baselines and the integrated build. Benchmark
   FLUX.2 and Z-Image at 512 and 1024 square, plus FLUX.3 once suitable weights
   are available. Keep fresh-process, persistent-process, cached-prompt, and
   changed-prompt results separate. Record host RAM, process VRAM, load time,
   denoising, VAE decode, and total time. Confirm device selection explicitly.

A successful integration should preserve upstream's resident-path speed while
completing Z-Image 1024 GPU decoding on the 5060 Ti and retaining a useful
streaming path for smaller GPUs. No persistent-process benchmark, FLUX.3
benchmark, or controlled ablation of individual kernel optimizations was
performed in this session.

## Integration on 2026-11-29

The integration branch uses the upstream FLUX.3 and device backends. Qwen3,
FLUX.2, FLUX.3 and Z-Image check free device memory before loading large weight
sets. When residency would leave less than 2 GiB free, they stream layers or
blocks and keep the activations on the device. Metal retains its residency
policy. The reserve is a heuristic and the required workspace grows with
resolution and reference count.

Z-Image uploads large BF16 matrices directly from the mapped checkpoint.
Its CPU fallback expands one block at a time if device inference has to fall
back. Final image decoding can release the transformer and retry on the GPU
after an allocation failure. If the transformer was released, the next image
reloads it. Convolution and attention scratch can use smaller tiles when an
allocation fails.

The next laptop experiment can reuse the 256-pixel FLUX.2 baseline described
above. For the 8 GiB path, the remaining performance questions are how much
weight retention and next-block prefetch help, and whether a smaller VAE
workspace can reclaim room for the display or higher resolutions.

Validation on the integration build used the same prompt, seed, checkpoints and
step counts as the earlier comparison. These are individual fresh-process runs
with variable filesystem caching. VRAM is sampled per process.

| 1024×1024 workload | GPU | Denoising | Total reported | Peak VRAM |
|---|---|---:|---:|---:|
| FLUX.2 Klein 4B | RTX 5060 Ti 16 GiB | 3.14 s | 6.1 s | 13.35 GiB |
| Z-Image Turbo BF16 | RTX 5060 Ti 16 GiB | 11.04 s | 49.1 s | 12.38 GiB |
| FLUX.2 Klein 4B | Ampere, 8 GiB | 7.47 s | 10.7 s | 6.48 GiB |
| Z-Image Turbo BF16 | Ampere, 8 GiB | 44.23 s | 59.8 s | 6.28 GiB |

All four completed on the GPU. The 5060 Ti ran the Z-Image transformer
resident and retried GPU VAE decoding after releasing it. The 8 GiB GPU streamed
Qwen3 and transformer weights on both models. Both CUDA builds and the CPU OpenBLAS build passed all
three FLUX.2 regression tests. A small synthetic FLUX.3 transformer with
reference conditioning produced identical GPU output with resident and
streamed weights. Full checkpoint FLUX.3 inference and ROCm and Metal runtime
testing remain open.
