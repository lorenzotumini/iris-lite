# Text encoder (Qwen3) and VAE decoder optimizations

This document covers the MX330 experiments outside the FLUX.2 transformer denoiser: Qwen3 prompt encoding and FP32 VAE decoding.

- [Qwen3 padding skip and exact embedding reuse](#qwen3-padding-skip-and-exact-embedding-reuse)
- [Mapped token lookup and packed FLUX.2 encoder](#mapped-token-lookup-and-packed-flux2-encoder)
- [Qwen3 projection profile (MLP chaining dropped)](#qwen3-projection-profile-mlp-chaining-dropped)
- [Tiled FP32 VAE decode](#tiled-fp32-vae-decode)
- [Chained FP32 VAE residual blocks (Dropped)](#chained-fp32-vae-residual-blocks-dropped)

---

## Qwen3 padding skip and exact embedding reuse

Tested on FLUX.2 Klein 4B (`5fe9e3d` / `660215c`, 4 OpenBLAS threads) with a 19-token apple prompt and a 211-token violin-workshop prompt (including chat template) across 27 Qwen3 layers producing `512 × 7680` FP32 embeddings.

1. **Omitting masked padding attention keys** (attention core only):

| Prompt | Baseline attention, median | Omit padded keys, median |
|---|---:|---:|
| Apple, 19 tokens | 2.15 s | 0.16 s |
| Violin workshop, 211 tokens | 1.68 s | 0.94 s |

2. **Also skipping key/value projections, key norm, and key RoPE for masked trailing rows** (integrated into Iris Lite; byte-identical embeddings across 3 alternating pairs per prompt):

| Prompt | Baseline forward, median | Trimmed forward, median | Median paired saving |
|---|---:|---:|---:|
| Apple, 19 tokens | 14.30 s | 10.66 s | 2.82 s |
| Violin workshop, 211 tokens | 13.77 s | 12.22 s | 2.03 s |

Paired savings ranged from 2.18–4.91 s (apple) and 1.51–2.84 s (workshop).

3. **Exact FP32 embedding export and reuse (`-e`):**
   Saving the `512 × 7680` tensor as a 15 MiB raw float file and loading it via `-e` in a fresh process skipped **1.1 s** Qwen3 load + **12.8 s** encoding (< 0.1 s load) and produced a byte-identical PNG (apple 512×512: 126.94 s fresh vs. 104.94 s reused, with 8.98 s denoising variance). Archive: `~/iris-lite-laptop/flux2-qwen3.eTWVhC`.

The CLI loads saved embeddings with `-e` for text-to-image. Reference-image
generation encodes its prompt and uses the same Qwen3 padding skip.

---

## Mapped token lookup and packed FLUX.2 encoder

The Qwen3 mmap loader now converts only the requested token rows into
the FP32 hidden state. This avoids allocating a 1,483.75 MiB FP32 table
and touching all 741.875 MiB of BF16 source data. The same lookup feeds
the CPU and GPU paths before the first block. Eager loading still owns
an FP32 table.

Compared `ddf8224` with the mapped lookup on the original 36-layer Qwen3
shards, using the compact INT8 Klein 4B model, MX330 hybrid CUDA, four
OpenBLAS threads and the bookshop prompt. Each fresh process saved a
512 × 7680 FP32 tensor using `--save-embeddings`. After warming both builds,
the pair order was old/new, new/old, old/new.

| Lookup | Qwen3 load (s) | Encode-only command wall (s) | Peak process RSS | Sampled peak VRAM |
|---|---|---|---:|---:|
| Entire FP32 table | 2.8 / 2.3 / 2.1 | 17.31 / 16.15 / 14.47 | 7.93 GiB | 199 MiB |
| Mapped rows | 0.3 / 0.2 / 0.1 | 16.64 / 11.45 / 13.59 | 5.79 GiB | 199 MiB |

Peak RSS during prompt encoding fell by **2.14 GiB**. Median Qwen3 load
time fell from 2.3 to 0.2 s. The command includes VAE initialization,
prompt encoding and saving the embeddings. Windows CPU samples ranged
from 17% to 100%, and forward times varied from 10.6 to 15.7 s. The
timings describe these runs only. All six files matched byte for byte.

FLUX.2 reads the outputs of zero-based layers 8, 17 and 26. The original
forward pass already stops there. [The encoder packer](../pack_flux2_encoder.py)
copies those first 27 layers, the token table and final norm to one BF16
Safetensors file and updates the encoder config. This saves **1.69 GiB
on disk** independently of the lookup change. The encoder directory
shrank from 7.49 to 5.80 GiB and the full compact INT8 model from
11.81 to 10.12 GiB. All 299 retained tensors matched their original
payloads byte for byte, and the packed encoder produced identical
embeddings. Z-Image and FLUX.3 use different output layers and require
their own encoders.

All three `make test` cases passed with the packed model. The suite
peaked at 7.62 GiB RSS across its child processes. The edit test incurred
over 360,000 major page faults while reading the checkpoint. Use the
paired encoder runs above for the lookup comparison.

Local model, scripts, exported embeddings, and logs are in
`~/iris-lite-laptop/flux2-qwen-lossless.KMG0Fp`.

---

## Qwen3 projection profile (MLP chaining dropped)

Instrumented the integrated Qwen3 padding path (`660215c`, 4 OpenBLAS threads, BF16 checkpoint): 135 CUDA projections and 54 CPU projections (K/V matrices) across 27 layers, reaching 199 MiB sampled GPU memory and 151.0 MiB explicit workspace. Uninstrumented controls took 13.9 s and 12.6 s; instrumented runs took 8.8–10.7 s.

| Component across one encode | Median across 4 runs |
|---|---:|
| CUDA projection wall time | 7.18 s |
| Device FP32 GEMMs | 3.66 s |
| Copy mapped BF16 weights into pinned host staging | 0.73 s |
| Upload BF16 weights | 1.71 s |
| Widen weights on GPU | 0.36 s |
| Upload input activations | 0.42 s |
| Read back output activations | 0.63 s |
| CPU BF16-to-FP32 conversion | 0.55 s |
| CPU GEMMs | 0.23 s |
| CPU SwiGLU | 0.13 s |

Chaining the 27 Qwen3 MLPs would remove ~1.63 GiB of activation transfers (~0.62–0.70 s), while still requiring GPU SwiGLU (CPU SwiGLU took 0.10–0.14 s). **Decision:** Dropped—kept separate projections. Archive: `~/iris-lite-laptop/flux2-qwen3-projections.GN3l3w`.

---

## Tiled FP32 VAE decode

Enabled by default (`IRIS_CUDA_VAE=0` disables). At 512×512, CPU profiling spent 24.7 of 29.0 s in convolutions, with 31 large 3×3 layers taking 23.5 s. The hybrid decoder uploads inputs and weights per eligible 3×3 convolution, builds `im2col` tiles on GPU, runs FP32 cuBLAS, and reuses the bounded denoising workspace.

Isolated decode of the saved 512×512 apple latent (4 OpenBLAS threads, CPU/GPU/GPU/CPU order):

| Decode path | Decode time | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|
| CPU | 29.39 s | 2.39 GiB | 47 MiB |
| MX330 | 9.67 s | 2.39 GiB | 599 MiB |
| MX330 | 8.88 s | 2.39 GiB | 599 MiB |
| CPU | 29.56 s | 2.39 GiB | 47 MiB |

Average decode time fell by **69%** (31 offloaded convolutions, 550.3 MiB explicit workspace, 11 of 786,432 RGB values differed by 1/255). Full 512×512 generation fell from 161.75–164.60 s (29.0–32.3 s decode) to 146.92 s (10.5 s decode).

---

## Chained FP32 VAE residual blocks (Dropped)

Tested keeping the inputs and intermediates of the two 128-channel, same-channel residual blocks at 512×512 on GPU through GroupNorm, SiLU, both tiled convolutions, and the residual add (avoiding 512 MiB of host–device transfers).

4 pairs of fresh processes decoding the saved apple latent (4 OpenBLAS threads, 896 MiB workspace cap):

| Metric | Separate convolutions | Chained residual blocks |
|---|---:|---:|
| Median time in the 2 measured blocks | 1.342 s | 0.915 s |
| Median full decode | 11.024 s | 10.391 s |
| Sampled peak VRAM | 599 MiB | 599 MiB |

Median paired saving was only **0.426 s** in the two blocks and **0.633 s** for the full decode (range: 0.453 s slower to 1.769 s faster). **Decision:** Dropped—kept separate convolution offload. Archive: `~/iris-lite-laptop/flux2-vae-residual.cKRk75`.
