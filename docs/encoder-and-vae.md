# Text encoding, reference images and VAE decoding

This document covers Qwen3 prompt encoding, text conditioning, reference encoding and image decoding on the laptop CPU and MX330.

- [Qwen3 padding skip and exact embedding reuse](#qwen3-padding-skip-and-exact-embedding-reuse)
- [Shorter Quality text conditioning](#shorter-quality-text-conditioning)
  - [Adaptive conditioning checks](#adaptive-conditioning-checks)
  - [Quality default](#quality-default)
  - [Portrait and multi-reference coverage](#portrait-and-multi-reference-coverage)
- [Mapped token lookup and packed FLUX.2 encoder](#mapped-token-lookup-and-packed-flux2-encoder)
- [INT8 Qwen3 weights](#int8-qwen3-weights)
  - [CPU VNNI for Qwen3](#cpu-vnni-for-qwen3)
  - [CPU VNNI integration](#cpu-vnni-integration)
  - [CPU Qwen3 with hybrid CUDA denoising](#cpu-qwen3-with-hybrid-cuda-denoising)
- [Q6_K gate and up weights in Qwen3](#q6_k-gate-and-up-weights-in-qwen3)
- [Qwen3 projection profile (MLP chaining dropped)](#qwen3-projection-profile-mlp-chaining-dropped)
- [Tiled FP32 VAE decode](#tiled-fp32-vae-decode)
- [TAEF2 preview decoder](#taef2-preview-decoder)
  - [Detail and two-step preview checks](#detail-and-two-step-preview-checks)
  - [TAEF2 integration](#taef2-integration)
  - [TAEF2 decoding in strips](#taef2-decoding-in-strips)
  - [TAEF2 on CPU (OpenBLAS)](#taef2-on-cpu-openblas)
  - [CPU TAEF2 convolution tiles](#cpu-taef2-convolution-tiles)
  - [Shared CPU convolution integration](#shared-cpu-convolution-integration)
- [Predicted previews during four-step Quality sampling](#predicted-previews-during-four-step-quality-sampling)
  - [Prediction integration](#prediction-integration)
- [Reference caching and the TAEF2 encoder](#reference-caching-and-the-taef2-encoder)
  - [Edit fidelity and multi-reference validation](#edit-fidelity-and-multi-reference-validation)
  - [Tiled FP32 original VAE encode](#tiled-fp32-original-vae-encode)
- [Host RAM during final decode](#host-ram-during-final-decode)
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

## Shorter Quality text conditioning

The lossless Qwen3 optimization above still produces 512 rows. The
FLUX.2 transformer attends to all of them, including contextualized padding.
Removing rows can therefore change the image even when every prompt token
fits. These tests kept the Quality weights, 512×512 canvas, four-step
schedule, seed per scene and TAEF2 decoder fixed.

### Saved embeddings

On the MX330, the hybrid build at `e717998` used four OpenBLAS threads.
The [raincoat and flower shop prompts](mx330-baseline-and-setup.md#one-step-klein-on-the-mx330)
used seeds 831 and 122 and occupied 37 and 40 rows including the template.
Both fresh 512-row exports and both reference PNGs reproduced the earlier
files byte for byte. Each shorter input was the first `rows × 7680 × 4`
bytes of that scene's FP32 export. The 48-row CLI warning is expected
because the file has the same size as a Fast embedding.

After warming the file cache, run order was 512, 128, 256, 48 for the
portrait and the reverse for the shop. Each cell below shows **denoising /
wall time** in seconds in a new CLI process. Wall time excludes encoding.
VRAM is the sampled device peak at 200 ms intervals.

| Quality rows | Portrait | Shop | Peak RSS | VRAM |
|---|---:|---:|---:|---:|
| 512 | 30.54 / 32.13 | 31.49 / 32.98 | 4.16 GiB | 439 MiB |
| 256 | 26.26 / 27.92 | 26.19 / 27.79 | 4.15 GiB | 387 MiB |
| 128, stock | 35.11 / 36.74 | 36.89 / 38.49 | 4.38 GiB | 363 MiB |
| 128, CUDA experiment | 24.93 / 26.58 | 23.90 / 25.78 | 4.14 GiB | 363 MiB |
| 48 | 23.36 / 24.99 | 24.13 / 25.80 | 4.13 GiB | 345 MiB |

The stock CUDA projection cutoff requires at least 256 rows with an
exception for 48-row text. At 128 rows, all 20 double-block calls lost
within-block residency. The separate CUDA build extended the short-text
exception in `projection_eligible` to 128 rows. Retesting the shop and
then the portrait restored all 20 calls and reduced double-block time
from 17.88–19.06 s to 8.28–8.75 s. All runs chained the single blocks.

Both scenes remained recognizable. The portrait changed expression,
hood and hand position. The shop kept the flowers, bicycle and green sign.
The shorter runs spelled BLOOM more clearly on the front, but the
48-row result simplified the storefront. Mean absolute RGB differences
from 512 rows were 19.32 / 27.37 at 256, 26.67 / 32.42 at 128 with CUDA
residency and 37.84 / 47.48 at 48 (portrait / shop, 0–255). These measure
how much the images changed, not their quality.

### Direct encoding

A second scratch change shortened Qwen3 padding after tokenization only
when the entire chat input fit. It allowed the same short-text CUDA
exception for full-length Qwen3 projections. In separate export processes,
wall times for the two prompts were 7.78–8.39 s at 512, 5.05–5.06 s at
256, 3.59–3.65 s at 128 and 3.25–3.30 s at 48. The 256- and 128-row
exports matched the corresponding 512-row prefixes byte for byte on
both prompts. At 48 rows the relative L2 difference was below 0.00008%.

### Fresh four-step generation

The [watercolor tram prompt](mx330-baseline-and-setup.md#rdm-prompt-and-resolution-checks)
used 39 tokens with the template and seed 294. One warm-cache run per
length included prompt encoding, denoising, decoding and PNG output,
in the order shown. The 512-row baseline used the stock binary.

| Rows | Encode | Denoise | Wall | Peak RSS | Sampled VRAM |
|---|---:|---:|---:|---:|---:|
| 512 | 7.5 s | 31.13 s | 39.70 s | 4.19 GiB | 439 MiB |
| 128 | 3.9 s | 24.32 s | 29.55 s | 4.16 GiB | 363 MiB |
| 48 | 3.3 s | 23.49 s | 28.22 s | 4.16 GiB | 345 MiB |

All three kept the yellow tram, umbrellas, church tower, lit windows
and snowy street. The 128-row run saved 10.15 s (25.6%). The 48-row run
saved another 1.33 s and changed the tram's angle and the skyline more.
Across the three scenes, 128 rows consistently stayed closer to the
512-row image than 48 did. Three short prompts cannot establish equivalent
quality or predict adherence on longer requests.

The laptop stayed on AC with at least 8.2 GiB available to Windows and
no WSL swap I/O during the runs. Median active GPU clocks were 1,708 MHz
and temperatures reached 71 °C. Windows CPU load varied. No GPU sampling
gap exceeded 0.3 s. Treat the wall times as spot checks.

Scripts, scratch diffs, logs, embeddings and PNGs are in
`~/iris-lite-laptop/quality-context.cC28OY` on WSL.

### Adaptive conditioning checks

On 2026-12-22 we tested choosing the smallest of 128, 256 and 512 rows
that fits the prompt **including the Qwen3 chat template**. A separate
tokenizer test checked token IDs and padding masks against a longer
reference at 127–129, 255–257 and 511–513 tokens. All tokens survived
through 512. At 513 the existing cap dropped the last token. An adaptive
mode should detect overflow before truncation and warn the user.

For the images we selected lengths manually. Each run used a fresh prompt
encode, Quality at 512×512, four steps, TAEF2 and four OpenBLAS threads
on the MX330. We used the stock 512-row CLI and the shorter experimental
build above. All nine runs kept intermediates on CUDA for all 20
double-block calls. Times include encoding and decoding.

| Scene | Seed | Tokens | 128 rows | 256 rows | 512 rows |
|---|---:|---:|---:|---:|---:|
| Violin maker | 773 | 75 | 33.46 s | — | 42.93 s |
| Teapot and cups | 731 | 65 | 39.02 s | — | 48.28 s |
| Railway poster | 246 | 119 | 31.71 s | 36.11 s | 43.68 s |
| Raincoat edit | 831 | 41 | 69.37 s | — | 114.90 s |

The railway poster had the most comparable Windows CPU loads (53–56%).
At 128 rows, text encoding fell from 9.7 to 5.1 s and denoising from
32.44 to 24.89 s. Wall time fell by 11.97 s (27.4%). Sampled peak VRAM
was 363 / 387 / 439 MiB at 128 / 256 / 512 rows. With only nine padding
rows left, the 128-row image still included the yellow suitcase and black
cat requested at the end. All three misplaced the clock. Extra padding
at 256 rows gave no clear advantage on this seed.

The portrait retained the glasses and workshop, with visible changes in
facial details. Both teapot images placed the cup and bowl on the correct
sides but drew only one of the two requested cups. Both edits changed
the yellow raincoat to red while keeping the face, pose, umbrella and
street recognizable.

The laptop stayed on AC with at least 6.6 GiB free on Windows and no WSL
swap I/O. Treat the portrait timing as approximate. Exclude the teapot
and edit pairs from speed comparisons. Windows CPU use averaged 76–88%
for the teapot and 50% versus 90% for the edit. Even reference encoding
took 19.5 versus 27.4 s for the same input.

This comparison covered one seed per scene. Logs, prompts, tokenizer
checks and PNGs are in `~/iris-lite-laptop/adaptive.IvBuXl` on WSL.

### Quality default

Quality now selects the smallest fitting length on the shared encoding
path for generation, edits and exports. The 128-row CUDA exception applies
to the short text projections in Qwen3 and the transformer. Use
`--text-context 512` to try the original conditioning if a detail looks
wrong. The longer context restores the previous behavior without
guaranteeing higher fidelity.

An interactive session has a fixed model and context policy. The cache
is cleared on entry and records the embedding size for the exact prompt.
Files loaded with `-e` retain their saved length. Keep separate exports
for different models, prompts and lengths.

On the MX330 the integrated default reproduced the experimental 128-row
railway poster PNG byte for byte, with all 20 double-block calls resident.
The 37-token raincoat prompt reproduced the 128-row experimental FP32
export and, with the override, the original 512-row export byte for byte.
`make test-compact` checked 128, 129 and 257 tokens, the fixed override,
saved embeddings and Fast. The three original BF16 `make test` comparisons
retained their previous image differences.

At 256×256, 256 image rows plus 128 text rows fell below the old 512-row
cutoff for single-block residency. With saved raincoat embeddings, a
one-step diagnostic took 6.11 s of denoising with 128 rows and 4.98 s
with 512. Allowing the shorter INT8 chain kept all 20 single blocks
resident at both 256×256 and 64×64. A warm 256×256 comparison took
3.44 s at 128 rows and 4.67 s at 512. Enabling transposed weights and
packed Q/K at 384 combined rows gave 3.39 and 3.50 s, so both cutoffs
stay at 512. Timings varied considerably (up to 6.97 s for a resident
128-row run). These single steps only check scheduling.
The integrated 64×64 and 256×256 PNGs matched the resident prototype
byte for byte. Logs are in `~/iris-lite-laptop/quality-auto.RS5egX` on WSL.

### Portrait and multi-reference coverage

On 2026-12-25 we ran five paired comparisons (`--text-context auto` vs.
`--text-context 512`, alternating order) on the MX330 (`482f55c`, Iris
Lite Quality, 512×512, four steps, TAEF2 encode/decode, four OpenBLAS
threads): two short-prompt portraits (128 vs. 512 rows), one 202-token
environmental portrait exercising the automatic **256-row** tier, and
two two-reference edits (128 vs. 512 rows).

All ten runs ran on AC power with zero WSL swap, 200 ms GPU sample gaps
of 0.21–0.22 s, median active GPU clocks of 1,683–1,733 MHz, peak
temperatures of 64–78 °C, and full residency (all 20 double blocks and
all four single-block sequences on CUDA).

| Scene (seed) | Tokens | Auto / 512 rows | Auto / 512 wall | Auto / 512 VRAM | Pairwise MAE (full / 32×32) | Visual summary |
|---|---:|---|---:|---:|---:|---|
| Conservatory portrait (`5101`) | 55 | 128 / 512 | 23.22 / 32.97 s | 363 / 439 MiB | 22.95 / 17.66 | Both natural and sharp; minor collar and background plant shifts. |
| Ramen chef portrait (`5102`) | 56 | 128 / 512 | 23.68 / 32.83 s | 363 / 439 MiB | 16.78 / 12.21 | Both clean hands and face; slight expression difference. |
| Watchmaker portrait (`5103`) | 202 | 256 / 512 | 29.93 / 35.00 s | 387 / 439 MiB | 33.79 / 25.45 | Both kept late-prompt lapel pin, tools and cat; 512 added a partial second cat on the windowsill. |
| Multi-ref: fox + courtyard (`3403`) | 38 | 128 / 512 | 67.23 / 82.42 s | 777 / 853 MiB | 36.16 / 24.71 | Both clean compositions; 512 held the original courtyard framing closer, 128 gave brighter fox eyes. |
| Multi-ref: portrait + bookshop (`4404`) | 41 | 128 / 512 | 69.03 / 82.71 s | 777 / 853 MiB | 10.03 / 6.03 | Both kept identity and crisp `OPEN` sign; 512 kept the turtleneck neckline closer. |

Adaptive conditioning cut wall time by **28–30%** on the 128-row
portraits (denoising 18.15–18.77 vs. 24.07–24.19 s, text encode
3.7–3.8 vs. 7.6–7.9 s), **14.5%** on the 256-row portrait (denoising
21.57 vs. 24.58 s), and **16.5–18.4%** on the two-reference edits
(denoising 61.51–61.63 vs. 72.08–72.71 s, peak workspace 728.0 vs.
805.7 MiB). Peak RSS dropped slightly (`4.16–4.17` vs. `4.20 GiB` for
portraits, `4.24` vs. `4.27 GiB` for two-reference edits). Neither length
consistently outperformed the other in visual quality. Keep
`--text-context auto` as the default and treat `--text-context 512` as an
optional override when a framing or clothing detail drifts.

Logs, telemetry, metrics and PNGs (including `comparison.png`) are in
`~/iris-lite-laptop/quality-ctx.rN2gKT` on WSL.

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

## INT8 Qwen3 weights

`pack_flux2_encoder.py --int8` passes the validated 27-layer BF16 encoder
to `iris-quantize --qwen3`. Each token embedding and each row of the 189
attention and MLP matrices uses symmetric signed INT8 with one FP32 scale.
The 109 normalization tensors retain their original BF16 data. Packing
took 48.28 s and peaked at 5.80 GiB process RSS on the laptop.

| Disk footprint (Klein 4B) | Packed BF16 encoder | INT8 encoder |
|---|---:|---:|
| Encoder directory | 5.80 GiB | 2.90 GiB |
| Complete model with compact INT8 transformer | 10.12 GiB | 7.22 GiB |

### Activation precision

The initial GPU trial reused the denoiser's row-wise activation
quantization and INT32 accumulation. With the bookshop prompt, the norm
of the first token at the first extraction layer fell from 16,814 to
8,604. This token dominates the full tensor norm. To also measure changes
elsewhere, we computed cosine similarity separately for each of the 512
positions and three 2,560-element layer outputs and averaged those scores.

| Bookshop encoder, compared with BF16 weights | Relative L2 error | Mean cosine |
|---|---:|---:|
| INT8 weights and row-quantized activations | 48.95% | 0.8537 |
| INT8 weights and FP32 activations | 2.28% | 0.9878 |

The hybrid CUDA encoder therefore streams INT8 weights and scales, expands
them on the GPU and uses FP32 GEMMs. Each prompt ran 135 CUDA projections,
with the 54 shorter key/value projections on CPU. CPU fallback shares the
transformer's 256-row dequantization code with a 9.5 MiB tile for Qwen3.
The CPU and hybrid INT8 bookshop embeddings differed by 0.00033% relative
L2. Dedicated device and Metal BF16 projection paths use CPU projection
fallback for compact Qwen3. Native device and Metal builds received syntax
checks only.

### CPU VNNI for Qwen3

On 2026-12-31 a scratch build reused the [CPU kernel](../iris_cpu_int8.c)
for all seven projections in each of 27 Qwen3 layers. A link-time wrapper
around `iris_linear_int8_cpu` selected FP32 or grouped INT8 activations
with the same compact weights and existing tile. The baseline used FP32
activations on CPU.

We ran fresh `--save-embeddings` processes with warm weights, AC power and
four OpenBLAS threads on the i7-1065G7. Each time is one wall-clock
observation including startup and export. We reversed the order between
Fast and Quality and again between the portrait and tram. These timings
apply to fresh prompts only.

| Prompt | Tokens / rows | FP32 | VNNI | Relative L2 error | Mean cosine at layers 9 / 18 / 27 |
|---|---:|---:|---:|---:|---:|
| Fast portrait | 43 / 48 | 2.84 s | 0.81 s | 0.41% | 0.9997 / 0.9990 / 0.9985 |
| Fast tram | 17 / 48 | 2.67 s | 0.75 s | 0.67% | 0.9989 / 0.9912 / 0.9835 |
| Quality portrait | 43 / 128 | 4.72 s | 1.48 s | 1.10% | 0.9991 / 0.9868 / 0.9792 |
| Quality tram | 17 / 128 | 4.86 s | 1.49 s | 1.22% | 0.9990 / 0.9870 / 0.9795 |
| Quality tram edit | 28 / 128 | 4.80 s | 1.56 s | 1.62% | 0.9993 / 0.9770 / 0.9683 |

The first token's layer 9 norm changed from 16,786 to 16,724.
Across the three layers, mean cosine on real tokens exceeded 0.9996
for every pair. Padding rows averaged 0.9764–0.9927 and one edit
padding row fell to 0.337 at layer 18. These rows still condition
the denoiser. On the Quality portrait, using VNNI only for attention
projections, only for gate and up, or only for the full MLP gave
mean cosines of 0.9973, 0.9946 and 0.9929 in 4.08, 3.75 and 2.90 s
respectively. All seven projections gave 0.9884 in 1.48 s.

We held the [integrated denoiser](mx330-baseline-and-setup.md#double-block-vnni-integration),
seeds, reference and TAEF2 fixed. Changing Qwen3 alone gave mean absolute
RGB differences of 2.01/255 for the 512×512 Fast portrait, 10.78/255 for
the 256×256 Fast tram and 1.25/255 for the two-step Quality edit. The
portrait and red tram edit stayed visually close. The yellow tram's
windows and overhead wires shifted. Local images, probe source
and encoding logs are in `misc/cpu-merged-Ze3Qsx` (ignored by Git).

### CPU VNNI integration

On 2027-01-01 we enabled grouped activation quantization by default
for compact FLUX.2 Qwen3 on CPUs with AVX-512 VNNI. The encoder and
denoiser share [CPU dispatch](../iris_kernels.c). Qwen3 reuses its
9.5 MiB FP32 tile for all 189 projections, including K/V on unpadded
rows. The weights and saved embedding format are unchanged.
`IRIS_CPU_VNNI=0` disables the optimization for both components.
Hybrid CUDA keeps FP32 activations even for projections assigned to CPU.

On the i7-1065G7 with four OpenBLAS threads, we exported each prompt
in two fresh processes, once per setting. The portrait uses the same
prompt as the trial above. Two descriptions of a violin workshop
exercised the longer adaptive contexts. Times include startup and
writing FP32 embeddings. Cosines average per row and extraction layer.

| Model and prompt | Tokens / rows | FP32 | VNNI | Relative L2 error | Real / padding cosine |
|---|---:|---:|---:|---:|---:|
| Fast portrait | 43 / 48 | 3.28 s | 1.31 s | 0.41% | 0.99977 / 0.99266 |
| Quality portrait | 43 / 128 | 5.71 s | 1.69 s | 1.10% | 0.99977 / 0.98260 |
| Quality workshop | 160 / 256 | 9.72 s | 3.06 s | 0.97% | 0.99974 / 0.98951 |
| Quality extended workshop | 312 / 512 | 18.80 s | 7.17 s | 1.22% | 0.99973 / 0.99030 |

Both portrait exports matched their respective prototype and FP32
controls byte for byte. The two longer prompts had finite outputs at
all layers. Their lowest cosines (0.709 and 0.693) occurred in padding
rows. We only checked embeddings for these prompts. Forced hybrid
CUDA reproduced the previous build's Quality portrait embeddings
byte for byte on the MX330.

The four-step Quality portrait (seed 5101, 512×512, TAEF2) took
73.87 s wall time with 4.58 GiB peak RSS. Compared with the same
denoiser using FP32 Qwen3 activations, the mean absolute RGB difference
was 9.27/255. The pose and expression stayed close, with changes to
hair, clothing and background. WSL recorded no swap I/O during this
render or the exports.

The one-step Fast run with the same prompt and seed reproduced the
prototype PNG byte for byte in 24.47 s at 4.52 GiB peak RSS. WSL read
1,346 swap pages and wrote 1,504 during this run. Both render times are
single observations. Host load and file cache conditions differed from
the previous runs, so use the paired exports above to judge encoder speed.
The GCC and Clang CPU kernel checks and all three FLUX.2 reference
tests on the CUDA build passed.
Local comparison images and logs are in `misc/cpu-qwen-KJmIT9`.

### CPU Qwen3 with hybrid CUDA denoising

On January 2, 2027, we compared the usual MX330 hybrid path with an
experimental build that ran all 189 compact Qwen3 projections on the
i7-1065G7 using AVX-512 VNNI. Simply bypassing CUDA projection dispatch
left CPU activations in FP32, as intended for individual hybrid fallbacks.
That preliminary trial took 3.1–4.2 s for text encoding. The VNNI trial
explicitly used grouped INT8 activations for the encoder only.

We ran Fast at 512×512 in fresh processes on AC power with the same
binary, eight OpenBLAS threads and a warm model cache. We reversed the
order for the second pair. Both paths used CUDA for all 25 attention
calls, all 25 resident transformer blocks and TAEF2 decode. Peak device
workspace stayed at 297.8 MiB and host RSS at about 4.16 GiB.

| Prompt and seed | Qwen3 placement | Encoding | Denoising | Wall time including PNG |
|---|---|---:|---:|---:|
| Portrait, 5101 (43 tokens) | CPU VNNI | 1.0 s | 4.53 s | 7.58 s |
| Portrait, 5101 | Hybrid CUDA | 2.7 s | 4.47 s | 9.18 s |
| Lisbon tram, 5102 (45 tokens) | Hybrid CUDA | 4.1 s | 4.43 s | 10.34 s |
| Lisbon tram, 5102 | CPU VNNI | 1.5 s | 4.53 s | 8.01 s |

Both pairs used Fast's 48-row context. The mean absolute RGB differences
were 4.67/255 for the portrait and 13.16/255 for the tram. The face and
pose stayed close. The poster retained its layout with visible changes
in the roofs, sky and lettering. Neither version produced legible text.
WSL recorded no swap traffic. Median background CPU use ranged from
2.7% to 3.0% across the four runs, with brief spikes. Hybrid text timing
varied, so treat the savings as observations on this laptop.

In a separate prompt-only check with four BLAS threads, the portrait
took 2.5 s on hybrid CUDA and 0.8 s on VNNI for Fast. Quality (128 rows)
took 3.1 s and 1.5 s respectively. Exported FP32 embeddings were finite.
Relative L2 differences versus hybrid were 0.41% for Fast and 1.10% for
Quality. We did not render a Quality pair in this trial.

We reproduced the VNNI portrait PNG byte for byte with the regular
CUDA/OpenBLAS CLI by saving the CPU embeddings and loading them for
hybrid generation. This workflow uses two processes. The table above
measures the single-process prototype.

```bash
model="$HOME/models/iris-lite-fast"
prompt="Close portrait of a smiling woman with curly dark hair and freckles in a sunlit botanical conservatory, olive linen jacket, shallow depth of field."
./iris -d "$model" --cuda-mode cpu -p "$prompt" --save-embeddings portrait.f32
./iris -d "$model" --cuda-mode hybrid -e portrait.f32 --seed 5101 -W 512 -H 512 -o portrait.png
```

**Decision.** Keep hybrid placement unchanged pending visual review and
tests on other hardware. The speed advantage applies to fresh prompts.
Reusing a saved embedding already skips Qwen3. Local logs and an
interactive image comparison are in `misc/hybrid-qwen-4PGTSG` (ignored
by Git).

### Prompt encoding on the MX330

Paired fresh processes after warmup, four OpenBLAS threads, CUDA 12.4
and the same compact INT8 transformer. Each command exported the FP32
embeddings with `--save-embeddings`. The table uses the encoder forward
times. The violin maker pair ran INT8 first and the other two ran BF16
first. Errors use the matching BF16 prompt as reference.

| Prompt | BF16 | INT8 | Relative L2 error | Mean cosine |
|---|---:|---:|---:|---:|
| Bookshop sign | 12.5 s | 8.7 s | 2.28% | 0.9878 |
| Violin maker | 13.9 s | 12.2 s | 2.49% | 0.9859 |
| Still life | 11.8 s | 8.3 s | 2.00% | 0.9896 |

Peak process RSS during prompt encoding fell from **5.76 to 3.21 GiB**,
and sampled peak VRAM from 199 to 191 MiB. The mean forward time fell from
12.73 to 9.73 s. Windows CPU samples ranged from 20% to 100% across these
pairs, median GPU clocks were 1,708–1,721 MHz and WSL recorded no swap I/O.
The three pairs give an initial speed estimate. Cached prompt embeddings
skip this stage.

All three `make test` cases passed with the compact INT8 encoder and
transformer. Mean absolute differences from the repository references
were 7.11/255 for the 64×64 cat, 6.66/255 for the 512×512 apple and
11.61/255 for the 256×256 reference edit. The suite peaked at **7.72 GiB**
process RSS. The earlier BF16 encoder suite reached 7.62 GiB under
different paging conditions. The large encoder savings therefore apply
to the prompt phase, and full generation still needs separate work.

On a small fixture, the generic and OpenBLAS paths matched an independently
dequantized FP32 encoder within 1e-5, including a partial final tile,
repeated prompts and both loader entry points. The sanitizer check exposed
a signed shift of negative exponents in `fast_expf`. The function now uses
unsigned exponent arithmetic.

The model, measurements, exported embeddings, and tests are in
`~/iris-lite-laptop/flux2-qwen-int8.nUrpc0`.

---

## Q6_K gate and up weights in Qwen3

The alternative Quality experiment on `ba31259` kept the 27-layer
INT8 encoder and replaced the 54 gate and up matrices with Q6_K.
Each matrix is 9,728 × 2,560. The packer started from the BF16 encoder
and used the mean squared input per channel across 512 positions of the
bookshop prompt as ggml importance weights. The violin maker and still
life were held out. The 54 packed matrices total 1,103,155,200 bytes,
saving **232.45 MiB** including the displaced INT8 scales.

The FP32 path expands the Q6_K blocks on the GPU and retains the existing
SGEMMs. A full unpacked gate matrix matched the ggml CPU reference byte
for byte. The other encoder projections and the token table retained
their INT8 weights. The baseline reproduced the archived FP32 embeddings.

### Embedding comparison

Each column compares against the corresponding BF16 embedding. Relative
L2 uses the whole tensor. Cosine is averaged over 512 positions and
three extracted layers.

| Prompt | INT8 L2 | Q6_K FP32 L2 | Q6_K direct L2 | INT8 cosine | Q6_K FP32 cosine | Q6_K direct cosine |
|---|---:|---:|---:|---:|---:|---:|
| Bookshop | 2.28% | 2.61% | 2.76% | 0.9878 | 0.9846 | 0.9824 |
| Violin maker | 2.49% | 2.99% | 3.59% | 0.9859 | 0.9803 | 0.9763 |
| Still life | 2.00% | 2.31% | 2.62% | 0.9896 | 0.9858 | 0.9830 |

The direct kernel uses ggml Q6_K multiplication with temporary Q8_1
activations for gate and up only. All other encoder projections retain
FP32 math. This limited use of quantized activations produced much
smaller deviations than the earlier full-encoder row-wise INT8 trial.
All three direct runs still diverged more from BF16 than the FP32 path.

### Encoder speed and memory

| Held-out prompt | INT8 forward | Q6_K FP32 forward | Q6_K direct forward |
|---|---:|---:|---:|
| Violin maker | 10.2 s | 8.1 s | 7.4 s |
| Still life | 8.6 s | 8.4 s | 7.5 s |

These are single observations per cell with four OpenBLAS threads.
No WSL swap activity was recorded for these encoder-only runs.
Summed CUDA event times for the 54 gate/up calls, including transfers,
were 5.34 / 3.34 / 2.11 s on the violin maker and 3.45 / 3.23 / 2.10 s
on the still life. The high INT8 violin time did not repeat in the
full generation. Direct multiplication saved about 1.2 s on these calls
versus the FP32 Q6_K path. Encoding peak RSS was 3.21 GiB for INT8 and
about 2.99 GiB for both Q6_K paths. Sampled VRAM peaked at 191 MiB.

See the [combined image and wall-time comparison](quantization.md#fused-int8-single-blocks-with-q5_k-double-blocks-and-q6_k-qwen3).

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

The [shared CUDA packing update](mx330-baseline-and-setup.md#packing-3x3-neighborhoods-on-cuda)
also speeds up TAEF2 and x2plus. Isolated TAEF2 decoding at 1024×1024
fell from 2.59 to 1.60 s with identical FP32 output.

Isolated decode of the saved 512×512 apple latent (4 OpenBLAS threads, CPU/GPU/GPU/CPU order):

| Decode path | Decode time | Peak RSS | Sampled peak VRAM |
|---|---:|---:|---:|
| CPU | 29.39 s | 2.39 GiB | 47 MiB |
| MX330 | 9.67 s | 2.39 GiB | 599 MiB |
| MX330 | 8.88 s | 2.39 GiB | 599 MiB |
| CPU | 29.56 s | 2.39 GiB | 47 MiB |

Average decode time fell by **69%** (31 offloaded convolutions, 550.3 MiB explicit workspace, 11 of 786,432 RGB values differed by 1/255). Full 512×512 generation fell from 161.75–164.60 s (29.0–32.3 s decode) to 146.92 s (10.5 s decode).

---

## TAEF2 preview decoder

A scratch CUDA build based on `0a131b4` tested the decoder from
[madebyollin/taef2](https://huggingface.co/madebyollin/taef2/tree/bd244ebfe4398c84fbf312a2f1c868c676b500e3).
The complete 10,723,524-byte Safetensors file matched the published SHA-256.
The [reference architecture](https://github.com/madebyollin/taesd/blob/main/taesd.py)
uses group normalization in the first three residual blocks. The prototype
unpatchifies the normalized FLUX.2 latent directly, skipping the original
VAE's batch denormalization. It reuses Iris Lite's tiled FP32 convolution
kernel and cuBLAS and keeps intermediate activations in one GPU workspace.

The MX330 decoded two saved four-step 512×512 latents with both decoders.
Timing starts after loading and CUDA initialization and ends when the
RGB bytes are ready. It includes weight transfers and excludes PNG writing.

| Input | Original VAE, repeat runs | TAEF2, first decode | TAEF2, next three | Mean absolute RGB difference (0–255) |
|---|---:|---:|---:|---:|
| Apple, seed 123 | 10.55 s | 0.642 s | 0.613–0.626 s | 2.35 |
| Bookshop, seed 56 | 10.66 and 11.49 s | 0.649 s | 0.627–0.641 s | 6.83 |

Initial original VAE times were 13.43 and 13.05 s with 3.9–4.3 s gaps
in the 100 ms GPU samples. The repeat runs above had maximum gaps of
0.21 s for the apple and 0.85 and 0.11 s for the bookshop. WSL swap
counters stayed flat. Treat **about 10 s saved per decode** as an
estimate. This experiment measured neither denoising nor full generation.

| Isolated decoder process | Peak workspace | Sampled peak VRAM | Peak RSS |
|---|---:|---:|---:|
| Original VAE | 550.3 MiB | 599 MiB | 1.45 GiB |
| TAEF2 | 206.7 MiB | 255 MiB | 0.21 GiB |

Both original VAE outputs matched the archived RGB pixels. Repeated
TAEF2 outputs were byte-identical. An independent NumPy implementation
agreed with CUDA to within one level per channel. Only 10 of 786,432
channel values differed for the apple and 26 for the bookshop.

TAEF2 preserved the apple's shape, the shop layout and the legible
`OPEN` sign. The books, rain and pavement reflections lost fine detail.
At 32×32 after box averaging, mean absolute RGB differences fell to
1.60 and 1.92.

Scratch sources, verifier, weights, images and logs are in
`~/iris-lite-laptop/flux2-taef2.IoCyzW`. The prototype only supports
512×512 decoding on the laptop and is separate from the shipping engine.

### Detail and two-step preview checks

The follow-up routed final decoding through TAEF2 inside a scratch CUDA
build at 512×512. Each run saved the final latent for a separate original
VAE decode. The prototype still loaded the original VAE at startup.
The violin maker and bookshop used saved Quality prompt embeddings.
The mint label used a fresh prompt. All three kept the 20 single blocks
chained on the GPU at every step.

| Scene and seed | Denoiser | TAEF2 including weight load | Whole-run sampled VRAM / peak RSS | RGB MAE at 512 / 32 px |
|---|---|---:|---:|---:|
| Violin maker, 914 | Quality, 4 steps | 0.72 s | 439 MiB / 4.48 GiB | 3.63 / 1.22 |
| Mint label, 407 | Quality, 4 steps | 0.59 s | 439 MiB / 4.51 GiB | 4.19 / 2.10 |
| Bookshop, 56 | Small Q4_K inputs, 2 steps | 0.64 and 0.57 s | 405 MiB / 3.79 GiB | 6.47 / 1.93 |

Mean absolute RGB differences compare the two decoders on each latent,
on a 0–255 scale at native size and after box averaging to 32×32. They
measure pixel change. The original VAE reproduced the archived
violin maker and Small bookshop pixels exactly. Independent NumPy TAEF2
decoding differed from CUDA by at most one level on 14, 16 and 20 of
786,432 channel values respectively.

- The portrait retained facial structure, expression and instrument
  placement. Fine hair, stubble and shirt texture looked softer.
- Both decoders kept `MINT` and the smaller `HERB FARM` legible. Fine
  letter edges, leaf veins and individual twine fibers differed.
- The two-step preview preserved the neon sign, framing and colors.
  Compared with the four-step Quality bookshop using the original VAE,
  the two-step Small preview had RGB MAE 30.62 with the original VAE
  and 30.86 with TAEF2. At 32×32 those values were 22.36 and 21.97.
  The decoder made little difference to the preview's usefulness here.

The cached-prompt Small run took 25.79 s wall time with a 2.18 s GPU
sampling gap. A repeat with identical latent and PNG bytes took **18.88 s**
including 16.76 s of denoising and 0.57 s of decoding. The maximum sample
gap was 0.22 s and swap counters stayed flat. Treat that as one observed
run. The two Quality runs had different prompt caching and host load,
so their wall times are unsuitable for comparing recipes.

The same scratch archive contains
`extended-build.sh`, `extended-run.sh`, the latents, PNGs and verification logs.

### TAEF2 integration

The [FLUX.2 decoder setting](../README.md#flux2-decoder-selection) applies
to BF16 and quantized transformers. The context selects the decoder once.
The [TAEF2 loader](../iris_taef2.c) validates tensor types, shapes and byte
counts and copies just the FP32 decoder weights. CPU and hybrid CUDA
execute the same layer sequence. The CUDA path uses a single weight upload,
three reusable activation buffers and the original VAE's tiled convolution
kernel. A failed offload restarts the same decoder on the CPU.

Automatic selection prefers installed TAEF2 weights. With TAEF2 decoding,
Iris only loads the original VAE if an edit uses the original encoder.
`--decoder original` selects the original VAE for final images, step
images and references unless the [encoder](#taef2-encoder-integration)
is explicitly overridden.

MX330 checks with the 4B model:

- All five 512×512 TAEF2 outputs agreed with the prototype within one
  level per channel. The original apple and bookshop decodes matched
  the archived RGB pixels exactly. CPU and CUDA matched at 144×80.
  At 256×192 a 32 MiB workspace forced CPU fallback, with at most one
  level of difference from CUDA.
- For the Quality 256×256 oil painting edit, the same latent decoded
  with the original VAE reproduced the previous Quality pixels exactly.
  TAEF2 changed fine brushstrokes. Its mean absolute RGB difference from
  the original Quality decode was 15.78/255. An independent NumPy TAEF2
  decode differed by one level in seven channel values.
- Against the repository's original VAE edit reference, Quality scored
  11.96 with the original decoder and 20.21 with TAEF2, exceeding the
  20.00 threshold. Reference tests now explicitly request the original
  decoder and retain the threshold. All three passed on Quality.
  `make test-taef2` checks automatic and explicit selection and a
  separate 48×32 NumPy reference. The same check passed on hybrid CUDA.

Integration logs and comparisons are in
`~/iris-lite-laptop/taef2-engine.24FzHE`.

### TAEF2 decoding in strips

The hybrid decoder can keep the three intermediate buffers at half
resolution and process the last 2× expansion in 128-row strips. The
five remaining 3×3 convolutions require five rows of context on each
side. Six rows keep the nearest-neighbor expansion aligned. Only the
center rows reach the output. Group normalization runs before the split.

Automatic sizing uses strips if a full frame would grow the workspace
beyond 640 MiB. An explicit cap selects strips when a full frame exceeds
that cap. Existing buffers large enough for a full decode are reused.
Both halves now use 128-row strips with a six-row halo: the decoder runs
the final five full-resolution convolutions in strips, and the encoder
runs the initial four convolutions plus the first stride-2 downsample in
strips before continuing at half resolution.

On 2026-12-24 the MX330 decoded seeded FP32 input tensors in separate
processes. Times include CUDA initialization. Each cell reports one run.

| Output | Full workspace | Strip workspace | Full decode | Strip decode |
|---|---:|---:|---:|---:|
| 1072×1040 | 830.7 MiB | 328.2 MiB | 3.03 s | 2.98 s |
| 1280×1280 | 1,214.1 MiB | 445.4 MiB | 4.33 s | 4.39 s |
| 1536×1536 | — | 603.6 MiB | — | 6.06 s |

At 1280 the full and strip outputs matched exactly. At 1072×1040 the
maximum FP32 error was `1.49e-7` with identical rounded RGB values.
At 1536, two different strip heights (128 and 192) produced identical
FP32 outputs. A full-frame check at that size would require over
1,728 MiB. See the [complete Fast runs](block-residency-and-chaining.md#adaptive-workspace-and-smaller-projection-buffers).

On 2026-12-25 the MX330 encoded synthetic RGB inputs through the matching
TAEF2 strip encoder (`IRIS_CUDA_OFFLOAD_MIB=1400` full-frame vs. default
adaptive strips):

| Input | Full workspace | Strip workspace | Full encode | Strip encode | Max FP32 diff |
|---|---:|---:|---:|---:|---:|
| 1072×1040 | 830.7 MiB | 328.2 MiB | 2.05 s | 1.72 s | `1.31e-6` |
| 1280×1280 | 1,214.1 MiB | 445.4 MiB | 2.37 s | 2.53 s | `0` (exact) |
| 1536×1536 | — | 603.6 MiB | — | 3.77 s | — |

### TAEF2 on CPU (OpenBLAS)

On 2026-12-26 we measured TAEF2 versus the original VAE outside the hybrid
CUDA path (`IRIS_CUDA_VAE=0`, four OpenBLAS threads on the laptop CPU) on
synthetic 512×512 and 1024×1024 inputs (`~/iris-lite-laptop/hires-finish.lDqB9Z`):

| Operation (CPU OpenBLAS, 4 threads) | Original VAE | TAEF2 | Speedup | Original / TAEF2 RSS |
|---|---:|---:|---:|---:|
| 512×512 encode | 29.19 s | 8.23 s | 3.5× | 2.00 / 0.95 GiB |
| 512×512 decode | 40.82 s | 8.68 s | 4.7× | 2.39 / 0.95 GiB |
| 1024×1024 encode | — | 16.22 s | — | — / 1.97 GiB |
| 1024×1024 decode | — | 19.37 s | — | — / 1.96 GiB |

### CPU TAEF2 convolution tiles

On the i7-1065G7, a 4 MiB target for 3×3 convolution tiles plus whole-row
copies cut standalone TAEF2 time by 64% for encoding and 67% for decoding.
These are scratch results against `8fb4254` on AC in WSL2, with native GCC
and four OpenBLAS threads.

**Where the time went.** [CPU convolution](../iris_kernels.c) builds a
matrix of input neighborhoods (`im2col`) for each BLAS multiplication.
One untiled 64-channel 3×3 layer at 512×512 uses 576 MiB for that matrix.
The baseline limit was 1 GiB for these layers and 32 MiB for RGB output.
In an instrumented baseline, filling the matrices took 2.56 of 4.55 s
to encode and 2.67 of 4.86 s to decode. Multiplication accounted for
another 1.72 and 1.86 s respectively.

**Experiments.** We swept 2–64 MiB on decode. With a 4 MiB target and
the original packing loop, one instrumented run took 2.31 s to encode
and 2.92 s to decode. For stride-one 3×3 layers with one pixel of padding,
we then copied the valid span of each row and zeroed only the borders.
Other strides kept the original packing loop. Reusing the allocation
across layers gave no consistent additional benefit. The 2 MiB trial
changed four RGB channel values by one level, so we excluded it.

**Confirmation.** Each call ran in a fresh process with per-layer timers
removed. We encoded the saved [Fast portrait](mx330-baseline-and-setup.md#vnni-cache-reuse-and-loop-unrolling)
and always decoded the same baseline latent. We timed just the TAEF2
calls, excluding file I/O and model loading. We ran the original, 4 MiB
and 8 MiB builds, then reversed the order. The table shows both times
and mean peak process RSS for each pair. The confirmation runs recorded
no major page faults or WSL swap I/O.

| 512×512 | Encode (s) | Decode (s) | Encode / decode peak RSS (MiB) |
|---|---:|---:|---:|
| Original | 4.08, 4.10 | 4.89, 4.89 | 787 / 790 |
| 4 MiB and row copies | 1.43, 1.48 | 1.59, 1.68 | 214 / 212 |
| 8 MiB and row copies | 1.62, 1.68 | 2.05, 2.06 | 218 / 216 |

Both variants matched the original encoder FP32 latents and decoded RGB
bytes exactly. The 4 MiB version also matched both outputs on deterministic
synthetic 384×320 and 768×512 inputs. At 768×512, decode took 7.74 → 2.88 s
and peak RSS fell from 1,179 to 312 MiB in one pair. Other BLAS kernels
or tile boundaries can change rounding.

Peak RSS here covers a standalone process. A full generation can peak
during an earlier phase. Local scripts, logs and the scratch patch are
in `misc/tae-tiles-p3EFla` (ignored by Git).

### Shared CPU convolution integration

The [BLAS convolution](../iris_kernels.c) now targets 4 MiB of temporary
storage per 3×3 tile, with a minimum of one output row. For stride one
and one pixel of padding, each kernel tap copies a contiguous span and
zeros the borders. Strided layers still gather individual pixels.
TAEF2, the original VAE and x2plus share this CPU path. The GPU kernels
are unchanged.

The original VAE encoder exposed a scratch overlap during the trial.
In a residual block that doubles the channel count, the second convolution
reads twice as many channels as the first. Its output started halfway
through that input. Packing the entire input before writing output hid
the overlap. With tiles, earlier writes corrupted subsequent reads.
The [residual block](../iris_vae.c) now places the output after the wider
input within the existing workspace.

**Standalone checks.** We used the same saved Fast portrait, resized
for the smaller cases, on AC with four OpenBLAS threads on the i7-1065G7.
Each encoder ran on the same RGB input and each decoder used a fixed
baseline latent. x2plus includes reading its local weights and the
default color correction. The TAEF2 controls are the two-run averages
above. The remaining entries are individual runs in fresh WSL2 processes.

| CPU operation | Before | Integrated | Peak RSS before → after |
|---|---:|---:|---:|
| TAEF2 encode, 512×512 | 4.09 s | 1.39 s | 787 → 214 MiB |
| TAEF2 decode, 512×512 | 4.89 s | 1.71 s | 790 → 212 MiB |
| Original VAE encode, 256×256 | 3.67 s | 2.16 s | 747 → 486 MiB |
| Original VAE decode, 256×256 | 7.89 s | 4.61 s | 1,150 → 574 MiB |
| x2plus, 192×192 → 384×384 | 13.33 s | 4.08 s | 202 → 93 MiB |

Both encoders matched their complete FP32 latents byte for byte. Both
decoders and x2plus matched every RGB byte. These comparisons use the
local OpenBLAS build. Other BLAS implementations can round differently.

**Full generation.** The 512×512 Fast portrait (seed 5101, fresh prompt,
VNNI) took 15.15 s wall time including PNG output. Denoising took
12.44 s and TAEF2 decode 1.7 s. Its PNG matched the [previous 19.29 s
run](mx330-baseline-and-setup.md#vnni-cache-reuse-and-loop-unrolling).
Those runs were separate, with different file I/O and denoising times.
Peak RSS stayed at 4,509 MiB in both. WSL recorded no swap I/O during
the integrated measurements.

`make test-cpu-conv` checks padding, strides, batches, bias, partial tiles
and the expanding VAE block without model weights. Local logs and scripts
are in `misc/conv-cpu-ysL0Ea` (ignored by Git).

---

## Predicted previews during four-step Quality sampling

On 2026-12-22 a scratch hybrid CUDA build based on `ca379b9` decoded
two views of each intermediate step on the MX330. The existing
`--show-steps` callback decodes the latent after the Euler update.
The experimental preview copies the latent **before** that update and
computes `z - t * v` with the velocity from the same transformer call.
Only the copy goes to TAEF2. The sampler follows the original schedule
of 1.000, 0.958, 0.884, 0.717 and 0.000 at 512×512. This explains why
even the third ordinary preview shows mostly noise.

Both scenes used Quality, 128 text rows, four steps and four OpenBLAS
threads. The portrait used a saved embedding (seed 831) and the railway
poster used the [119-token prompt](#adaptive-conditioning-checks)
(seed 246). Each cell gives the mean absolute RGB difference from the
four-step final on a 0–255 scale. Lower values mean closer pixels,
without measuring image quality.

| Scene and preview | Step 1 | Step 2 | Step 3 |
|---|---:|---:|---:|
| Raincoat, current | 70.86 | 67.31 | 57.79 |
| Raincoat, predicted | 47.20 | 27.12 | 14.78 |
| Railway, current | 64.62 | 60.77 | 51.57 |
| Railway, predicted | 51.63 | 20.66 | 9.51 |

The first prediction established framing but distorted the face and
exaggerated colors. Step 2 showed the portrait's pose, umbrella and
lighting, and the poster's station, train, clock and suitcase. The
woman's gaze changed later and the cat looked like a bird until step 3.
A separate two-step portrait with the same embedding and seed scored
30.92. Both four-step finals exactly matched archived PNGs without previews.

**Pause and continue.** A second scratch build decoded only the step-2
prediction and waited for input in the same process. With the saved
portrait embedding and all transformer file pages verified in the Linux
page cache, the preview was ready at **10.80 s** from CLI startup.
The copy and prediction took 0.20 ms and TAEF2 took 618 ms. After a
1.05 s scripted pause, steps 3 and 4 completed without repeating a
transformer call. Total wall time was 21.97 s including the pause.
The preview and final PNG both matched the uninterrupted trial exactly.

These are spot checks. A separate pause run took 27.45 s to preview
with a 21.23 s first step. Cache state was unverified in that run.
The fresh poster run reached its second prediction at 20.16 s including
both first-step previews and file writes. Sampled peak VRAM was 363 MiB
across the runs, with no WSL swap activity. This trial covered two
text-to-image examples. Editing and other samplers remain untested.
Scratch code, timings and images are in
`~/iris-lite-laptop/predicted.5rJ111` on WSL.

### Prediction integration

The [FLUX.2 Euler update](../iris_sample.c) now computes a clean prediction
only when requested, before each non-final update replaces the current
latent. The distilled and classifier-free guidance paths share this code
for generation and both kinds of editing. With guidance, both outputs
use the combined velocity. The prediction reuses the spent velocity
buffer. No extra transformer pass or separate persistent latent is needed.

The [CLI](../README.md#saving-intermediate-images) can display or save
predictions independently of the ordinary step images. A [library
callback](../README.md#capturing-predictions-without-decoding) can retain
the FP32 values for later decoding. At 512×512, retaining all three
predictions from a four-step run costs 1.5 MiB. Pausing remains a
prototype feature.

Checks on 2026-12-23 used the MX330 hybrid build and TAEF2 for Quality.

- The railway poster command saved six intermediate PNGs without terminal
  graphics. Every decoded RGB byte matched the corresponding scratch
  preview. The final PNG matched the archived four-step output exactly.
- The two-step raincoat edit saved one prediction and reproduced the
  previous final PNG byte for byte. An interactive two-reference run
  at 128×96 saved both kinds of previews with seed 88. The final image
  remained available to `!save` and kept its expected reference number.
- Captured iTerm2 payloads matched the saved 48×32 test images. A missing
  output directory reported a save failure.
- All three original VAE BF16 regression comparisons passed.
  `make test-predictions` uses known velocities and a nonuniform schedule
  to check all six samplers, callback counts and equal final latents
  with and without predictions. The guidance checks use synthetic inputs.

Integration outputs and logs are in `~/iris-lite-laptop/previews.Ew5MFT`
on WSL.

---

## Reference caching and the TAEF2 encoder

Two changes target different parts of a FLUX.2 edit. The cache skips
encoding an unchanged reference. A smaller encoder can speed up the
first use of a reference, including a new image selected with `$`.

### Exact reference reuse

The interactive CLI enables `iris_set_reference_cache(ctx, 1)` for the
session. Other library clients opt in. Single and multi-reference edits
share `iris_encode_image` after resizing and fitting the attention budget.
The key includes width, height, channel count and every prepared pixel
byte. Prompts, seeds and reference positions can change independently.
Each caller owns its returned FP32 latent, so eviction cannot invalidate
another reference in the same edit.

The context retains at most four entries in most-recently-used order
within 8 MiB of host memory. A 512×512 RGB entry uses 768 KiB of pixels
and 512 KiB of latent data. Oversized entries bypass the cache. Disabling
the cache or freeing the context releases all entries. No GPU memory
or disk storage is reserved for it.

The 512×512 raincoat reference took **15.84 s** to encode with the
original VAE. After reloading the PNG, 32 lookups averaged **0.057 ms**
including the copy into caller-owned memory. All returned the same
latent bytes. The subsequent two-step Quality edit made no second
encoder call and reproduced the earlier uncached PNG byte for byte.
File loading, resizing, prompt encoding and sampling are separate costs.

An interactive Quality check loaded two 64×64 images, edited `$1`
twice and then combined `$1 $2`. A counter recorded exactly two VAE
encoder calls, one per distinct image. `make test-reference-cache`
checks pixel changes, dimensions, ownership, eviction and cache clearing
without a model. It also passed with AddressSanitizer and UndefinedBehaviorSanitizer.
All three BF16 `make test` comparisons passed.

### TAEF2 encoder trial

The installed [TAEF2 checkpoint](https://huggingface.co/madebyollin/taef2)
contains both halves of the autoencoder. The scratch hybrid CUDA build
used the [upstream encoder architecture](https://github.com/madebyollin/taesd/blob/main/taesd.py)
with RGB in [0, 1], three stride-two convolutions and 2×2 packing of
the 32 output channels. The maximum absolute difference against an
independent NumPy implementation was 0.0000086 across 131,072 values.

| 512×512 reference | Original encode | TAEF2 encode | Original / TAEF2 reconstruction error |
|---|---:|---:|---:|
| Raincoat, fresh process | 15.84 s | 1.81 s | 3.43 / 3.59 |
| Bookshop, CUDA initialized | 17.45 s | 0.58 s | 6.90 / 7.05 |

These are single observations on the MX330 with four OpenBLAS threads.
Encoding includes first-use weight loading and cache insertion. The
bookshop run initialized CUDA with a small decode first and reversed
encoder order. Both reconstructions used the TAEF2 decoder. Error is
mean absolute RGB difference from the source on a 0–255 scale.

Only the raincoat test included denoising. Quality used two steps, seed
831 and 128 text rows, with the same instruction to change the coat to
red while preserving the woman, umbrella and background. Both outputs
followed the instruction. Facial shading and umbrella detail changed
slightly. The mean absolute difference between the two edits was 4.48.
The bookshop sign stayed legible, with small differences in fine texture.

Peak RSS across the raincoat test was 4.54 / 4.21 GiB and sampled peak
VRAM was 569 MiB in both runs. Windows CPU use averaged 49% / 40% during
the raincoat runs and 23% / 46% in bookshop run order. No WSL swapping
was observed. Treat the timings as indicative. Scratch sources, logs
and images are in `~/iris-lite-laptop/refcache.6hSRWN` on WSL.

### TAEF2 encoder integration

The [FLUX.2 defaults](../README.md#flux2-decoder-selection) now use both
halves of the same 10.7 MB checkpoint. The loader checks encoder tensor
metadata at startup and copies its weights on first use. Both CPU and
hybrid CUDA reuse the decoder's residual blocks and three activation
buffers. The encoder downsamples with stride two. Its packed output
already has the normalization the transformer expects.

On the MX330, the default loader reproduced the trial's 512×512 reference
latent, reconstruction and two-step Quality raincoat edit byte for byte.
The test counted one encoder call across the initial encode, 32 repeated
lookups and the edit. The visual comparison covers only one denoised edit.
Use `--encoder original` to check a sensitive detail with the same decoder.

- `make test-taef2` checked both directions against independent 48×32
  NumPy references and tested mixed selections. The same test passed with
  hybrid CUDA and with `IRIS_CUDA_VAE=0`.
- With an invalid encoder tensor, automatic selection kept the valid
  TAEF2 decoder and used the original encoder. Explicit `--encoder taef2`
  rejected the file. With no TAEF2 file both defaults used the original VAE.
- All three BF16 `make test` comparisons passed with `--decoder original`.
  The reference cache checks and 14 offline downloader tests also passed.

Logs and comparisons are in `~/iris-lite-laptop/tae-merge.O7eObT` on WSL.

### Edit fidelity and multi-reference validation

On 2026-12-25 we compared the default TAEF2 reference encoder against
`--encoder original` across single-reference identity, fine detail and
lettering, a three-pass repeated edit chain, a pass-2 crossover control,
and two two-reference compositions on the MX330 (`30475e9`, Iris Lite
Quality, 512×512, four steps, four OpenBLAS threads). Every run fixed
`--decoder taef2` and `--text-context auto` (verified at 128 rows for all
prompts, 31–52 tokens) and alternated encoder order across pairs.

All 16 runs ran on AC power with 100% transformer page residency
(`994,734 / 994,734` pages) verified before startup, zero WSL swap I/O,
median active GPU clocks of 1,708–1,721 MHz, peak GPU temperatures of
69–77 °C and maximum 200 ms GPU sampling gaps of 0.21–0.68 s. Every run
kept all 20 double blocks and all four single-block sequences GPU-resident.

| Case (seed) | Refs | Orig. / TAEF2 ref encode | Orig. / TAEF2 wall | Pairwise MAE (full / 32×32) | Visual summary |
|---|---:|---:|---:|---:|---|
| Portrait pass 1 (`1401`) | 1 | 16.3 / 0.3 s | 57.59 / 41.89 s | 7.33 / 4.83 | Both preserved identity, glasses, open smile, beard and background figure closely. |
| Portrait pass 2, chained (`1402`) | 1 | 16.0 / 0.3 s | 57.40 / 47.44 s | 11.53 / 8.15 | Original kept direct gaze and open smile; TAEF2 tightened to a closed-lip smile. |
| Portrait pass 3, chained (`1403`) | 1 | 16.6 / 0.3 s | 59.42 / 42.55 s | 20.32 / 14.24 | Original retained gaze, open smile and background figure; TAEF2 turned the gaze toward the window and replaced the background figure with a lamp. |
| Herbs in-place (`2403`) | 1 | 16.5 / 0.3 s | 62.33 / 41.60 s | 21.43 / 13.79 | Original kept `MINT` and `HERB FARM` crisp while repainting the pot and cloth; TAEF2 merged `MINT` into `MNT`, garbled `HERB FARM` into `HRB FARM` and left a terracotta rim. |
| Herbs reframed (`2402`) | 1 | 16.4 / 0.3 s | 57.77 / 41.43 s | 24.66 / 17.79 | Zooming out shrank the tag so both lost `HERB FARM`; original notched one tag corner while TAEF2 kept a clean rectangle. |
| Multi-ref: fox + courtyard (`3403`) | 2 | ~47.9 / ~1.4 s* | 113.93 / 67.04 s | 31.70 / 20.79 | Both placed the fox on the well cleanly; original kept carved archway detail sharper (leftward profile vs. slight rightward turn). |
| Multi-ref: portrait + bookshop (`4404`) | 2 | ~41.5 / ~1.4 s* | 108.29 / 66.91 s | 7.77 / 4.36 | Both combined identity and crisp `OPEN` neon sign; original held head width and distant brick detail slightly closer. |

\*`iris_multiref` does not emit a separate reference-encode timer; the
multi-reference encode column shows residual wall time outside text
encoding (3.8–4.8 s), denoising (61.27–61.60 s) and decode (0.4 s).

- **Speed and memory.** With the packed 3×3 CUDA convolution, TAEF2
  encoded each 512×512 reference in **0.3 s** versus **16.0–17.7 s** for
  the original VAE. Denoising stayed steady at 36.24–36.75 s for single
  edits (2,176 tokens, 521.0 MiB peak workspace, 569 MiB sampled VRAM)
  and 61.27–61.60 s for two-reference edits (3,200 tokens, 728.0 MiB peak
  workspace, 777 MiB sampled VRAM). Peak RSS fell from 4.51 to 4.21 GiB
  on single edits and from 4.57 to 4.24 GiB on two-reference edits.
- **In-place lettering and texture.** On the uncropped herb pot edit,
  comparing preserved crops against the source gave tag MAE **41.51** vs.
  **54.19** (PSNR 11.17 vs. 9.57 dB) and leaf MAE **27.46** vs. **34.82**
  (PSNR 15.60 vs. 13.93 dB) for original vs. TAEF2. Because both runs
  shared `--decoder taef2`, the `MINT` → `MNT` and `HERB FARM` → `HRB FARM`
  degradation came directly from the TAEF2 reference encoder.
- **Compounding across repeated edits.** In the three-pass portrait chain,
  each encoder fed its own previous output into the next edit. Pairwise
  divergence grew monotonically (`7.33 → 11.53 → 20.32` full MAE;
  `4.83 → 8.15 → 14.24` at 32×32). A pass-2 crossover check (seed 1402)
  confirmed that drift comes from both the pass-2 encoder and accumulated
  pass-1 shifts: feeding pass 1's `original` image into `--encoder taef2`
  already tightened the smile (MAE 9.23 vs. `portrait2-orig`, 45.11 s),
  whereas feeding pass 1's `taef2` image into `--encoder original` kept
  the open smile and direct gaze (MAE 6.93 vs. `portrait2-tae`, 59.46 s).

**Decision:** Keep TAEF2 as the default reference encoder—it saves
~5 s per single-reference edit and ~9 s per two-reference edit after
[offloading the original encoder](#tiled-fp32-original-vae-encode)
(~16 s and ~41–47 s before offload) at ~0.3 GiB lower peak RSS, and
performs well on one-pass portrait edits and multi-reference compositions.
Recommend `--encoder original` when preserving small in-place lettering,
tight fine detail, or identity across multi-pass chained edits.

Scripts, logs, telemetry, metrics and PNGs (including `comparison.png`)
are in `~/iris-lite-laptop/edit-fidelity.PA4dw5` on WSL.

### Tiled FP32 original VAE encode

The fidelity runs above revealed that `iris_vae_encode` in
[`iris_vae.c`](../iris_vae.c) still called CPU `vae_conv2d` for every
3×3 `stride=1, padding=1` convolution, leaving `--encoder original` on
OpenBLAS even though `iris_vae_decode` already offloaded those shapes
through `iris_cuda_offload_vae_conv` (with the 9-tap packed CUDA kernel).

Renaming `vae_decode_conv2d` to `vae_offload_conv2d` and routing
`enc_down_blocks`, `enc_mid_block1`, `enc_mid_block2`, and `enc_conv_out`
through it offloaded all 21 large stride-1 encoder convolutions on
`make cuda-offload` while respecting `IRIS_CUDA_VAE=0`. A follow-up added
a `pad` parameter to `vae_im2col` and `iris_cuda_offload_vae_conv` so the
three asymmetric `stride=2, pad=0` `enc_downsample` layers also run on
CUDA (all **24** heavy 3×3 encoder convolutions).

On 2026-12-25 on the MX330 (four OpenBLAS threads), an isolated 512×512
original VAE encode of `herbs.png` (`CPU / CUDA / CUDA / CPU` order) fell
from **16.140 / 16.037 s** (avg 16.09 s) to **5.712 / 5.257 s** (avg
5.48 s, **66% faster**) with stride-1 offload, and further to
**4.816 / 4.565 s** (avg **4.69 s**, **72% faster** vs. 16.802 / 16.227 s
CPU control) at **274.6 MiB** peak device workspace with all 24 convs
offloaded. The CUDA latent matched CPU to `max_abs = 1.24e-5` and
`rel_l2 = 1.14e-6` (cosine `1.000000`), and repeated CUDA runs were
byte-identical.

Re-running four `--encoder original` Quality edits (`--decoder taef2`,
4 steps, 128 text rows, 512×512) with the updated binary:

| Case (seed) | Refs | CPU-enc / CUDA-enc ref | CPU-enc / CUDA-enc wall | TAEF2 wall | Peak RSS / sampled VRAM |
|---|---:|---:|---:|---:|---|
| Portrait pass 1 (`1401`) | 1 | 16.3 / 5.6 s | 57.59 / 49.63 s | 41.89 s | 4.51 GiB / 569 MiB |
| Herbs in-place (`2403`) | 1 | 16.5 / 5.6 s | 62.33 / 46.43 s | 41.60 s | 4.51 GiB / 569 MiB |
| Multi-ref: fox + courtyard (`3403`) | 2 | — | 113.93 / 75.69 s | 67.04 s | 4.57 GiB / 777 MiB |
| Multi-ref: portrait + bookshop (`4404`) | 2 | — | 108.29 / 76.33 s | 66.91 s | 4.57 GiB / 777 MiB |

Peak device workspace (`521.0` / `728.0 MiB`), sampled VRAM, peak RSS,
and full GPU block residency were unchanged. Visual inspection confirmed
sharp `MINT` / `HERB FARM` lettering and portrait fidelity (end-to-end
RGB MAE 1.35–2.99/255 vs. the CPU-encoded originals from FP32 rounding
through four denoising steps). `make test-taef2`, `make test-reference-cache`,
`make test-cuda-conv`, a non-CUDA `blas` compile check of `iris_vae.c`,
and all three BF16 `run_test.py` regression checks (`1.14`, `2.12`, `8.29`)
passed.

---

## Host RAM during final decode

The original 512×512 decode added 1.91 GiB of anonymous memory while
3.79 GiB of transformer pages remained mapped and resident. The final
128-channel to RGB convolution alone built a 1,023.75 MiB temporary matrix.

On Linux, the CPU and hybrid FLUX.2 samplers now call `madvise(MADV_DONTNEED)`
on the read-only transformer shards and optional INT8 sidecar after the
last step. The next image can reuse the transformer. Linux may retain
file data in its reclaimable page cache. Each host VAE pass allocates
scratch for its image dimensions and frees it on return, including
reference encoding. The runs below used a 32 MiB tile budget for BLAS
convolutions with three output channels. [Shared CPU convolution](#shared-cpu-convolution-integration)
later reduced the target for all 3×3 layers to 4 MiB. The hybrid GPU
convolution schedule is unchanged.

MX330 under WSL, four OpenBLAS threads, 6.87 GiB compact INT8 model,
saved bookshop embedding, seed 56, one step at 512×512. Each process
generated the same image twice with one context. Process high-water
marks came from `/proc`, with sampled RSS by phase. No process swapped.

| Version | Peak through first image | Peak through both images | Second transformer load | Decode times |
|---|---:|---:|---:|---:|
| Before (`8afd9f9`) | 7.36 GiB | 7.36 GiB | None | 14.8 / 15.5 s |
| Unload transformer only | 5.46 GiB | 6.36 GiB | 1.4 s | 16.9 / 15.7 s |
| Release mapped pages and bound VAE scratch | 5.46 GiB | 5.46 GiB | None | 13.4 / 13.2 s |

With the combined changes, denoising set the peak. Decode reached
2.63 GiB RSS and peak anonymous RSS across both images fell from
3.43 to 2.49 GiB. All PNGs matched byte for byte. Sampling gaps reached
0.74 s, so the timings give only a rough comparison.

All three FLUX.2 `make test` PNGs matched the archived compact INT8
outputs byte for byte. With fresh prompts, peak RSS reached 5.49 GiB
in the four-step 512×512 test, 5.48 GiB in the 256×256 reference edit,
and 5.53 GiB in the 64×64 test. No swap was observed. A CPU check with
AddressSanitizer and UndefinedBehaviorSanitizer reused one VAE for
three encode/decode pairs of different sizes, including rectangular inputs.

An isolated 512×512 FP32 RGB convolution on deterministic synthetic
inputs ran in 1.25 / 0.61 / 0.72 / 1.04 s in original, tiled, tiled,
original order. Peak RSS fell by about 992 MiB. All FP32 outputs matched
byte for byte. Archive in `~/iris-lite-laptop/flux2-ram-cycle.bqCcla`.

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
