# Iris Lite · Local image generation with limited memory

Iris Lite is a [fork of Iris](https://github.com/antirez/iris.c) for
generating images locally on laptops and desktops with limited RAM or VRAM.
It keeps the pure C inference engine, streams weights to small GPUs (or runs
on CPU with memory-mapped weights and optional BLAS), and works offline once
a model is downloaded.

If you have limited memory, start with the two compact INT8 **FLUX.2 Klein 4B**
models shipped by Iris Lite:

- **[Iris Lite Quality](https://huggingface.co/lorenzotumini/iris-lite-quality)** (6.87 GiB, 4 steps): recommended default for
  finished images, editing (`-i`), and multi-reference generation. Use
  `--steps 2` for a quick preview or [progressive resolution](#progressive-resolution)
  to speed up large images.
- **[Iris Lite Fast](https://huggingface.co/lorenzotumini/iris-lite-fast)** (6.87 GiB, 1 step): built on EPFL VITA's RDM
  transformer for fast text-to-image drafts at 512×512. Keep prompts short
  (48 Qwen3 tokens including chat template; longer prompts are truncated).
  Because it uses a separately trained transformer, the same seed can produce
  different compositions than Quality.

Run `./download_model.sh lite` to install both models in **10.66 GiB**
using hard links and add the 10.7 MB TAEF2 image encoder and decoder to the shared cache.
For larger output, [enlarge a selected image 2×](#upscaling) with Lanczos
or install the optional 67 MB x2plus model.

All original BF16 model families remain supported:

- **FLUX.2 Klein** (Black Forest Labs):
  - **4B distilled** (4 steps, auto guidance 1.0, fast; base for Quality).
  - **4B base** (50 steps default, CFG, slower with more variety).
  - **9B distilled** (4 steps, higher quality, non-commercial license).
  - **9B base** (50 steps, CFG, highest quality, non-commercial license).
- **Z-Image-Turbo** (Tongyi-MAI):
  - **6B** (8 NFE / 9 scheduler steps, no CFG, fast).
- **FLUX.3 Image Klein** (Black Forest Labs):
  - **5.6B distilled** (16 steps default, trained for 4–16, no CFG, FLUX Kommunity License).
  - **5.6B base** (50 steps, CFG, FLUX Kommunity License). Implemented but not yet tested (weights were inaccessible at the time of writing).
  - Text-to-image, editing (`-i image`), and multi-reference (`-i` repeated).

Iris Lite provides Metal (Apple), CUDA (NVIDIA), ROCm (AMD), and CPU backends.
One [CUDA build](#cuda-execution-modes) can keep weights on the GPU, stream
them, or offload selected operations from the CPU.

## Quick Start

On Linux or WSL, install Git, Make, a C compiler, and the OpenBLAS
development package (`libopenblas-dev` on Debian/Ubuntu, `openblas-devel` on
Fedora). Choose one build for your hardware:

```bash
git clone https://github.com/lorenzotumini/iris-lite.git
cd iris-lite
```

| Hardware | Build | How it uses memory |
| --- | --- | --- |
| CPU-only or no usable GPU backend | `make blas` | CPU inference with memory-mapped weights (OpenBLAS on Linux, Accelerate on macOS). |
| CPU binary for other machines of the same architecture | `make blas-portable` | Uses the compiler's baseline CPU target with [runtime INT8 dispatch](#cpu-int8-projections). |
| NVIDIA GPU (Linux / WSL) | `make cuda` | Selects device or hybrid CUDA automatically. Requires a toolkit with `nvcc` and cuBLAS that supports your GPU. |

### Generate your first image

These commands use the CPU build. Substitute `make cuda` for automatic
NVIDIA inference. The download script uses curl and `sha256sum` or `shasum`
to fetch and verify **Iris Lite Quality** (6.87 GiB).

```bash
make blas
./download_model.sh quality
./iris -d iris-lite-quality -p "A red apple on a wooden table" \
  -W 512 -H 512 --seed 123 -o apple.png
```

Quality automatically uses 128, 256 or 512 text positions to fit the prompt
and chat template. Iris warns if the total exceeds 512 and truncates it.
If a face, detail or composition looks off, try the same seed with
`--text-context 512`. This restores the original conditioning and can
produce a different result. It takes longer for short prompts.

The original BF16 distilled FLUX.2 Klein 4B model keeps 512 positions by
default. Pass `--text-context adaptive` to use Quality's shorter padding
for this model, or call `iris_set_text_context(ctx, IRIS_TEXT_CONTEXT_ADAPTIVE)`.
This can change the image even with the same seed. See the
[BF16 CUDA measurements](docs/desktop-cuda.md#bf16-on-desktop-cuda).

For one-step text-to-image drafts, download **Fast** instead:

```bash
./download_model.sh fast
./iris -d iris-lite-fast -p "Watercolor of a yellow tram crossing a snowy square at dusk" \
  --seed 294 -o tram.png
```

Fast defaults to 512×512 and one step. All FLUX.2 downloads include
[TAEF2](#flux2-decoder-selection), including individual model installs.
The [Python downloader](#model-download) accepts the same model names.
Keep memory mapping enabled to reduce RAM use and run `./iris --help` for all options.

The examples below also apply to upstream checkpoints—substitute your
installed model directory for `flux-klein-4b`. Use Quality for editing and
omit `--steps` for Fast.

## Example Output

![Woman with sunglasses](images/woman_with_sunglasses.png)

*Generated with: `./iris -d flux-klein-4b -p "A picture of a woman in 1960 America. Sunglasses. ASA 400 film. Black and White." -W 512 -H 512 -o woman.png`*

### Image-to-Image Example

![antirez to drawing](images/antirez_to_drawing.png)

*Generated with: `./iris -i antirez.png -o antirez_to_drawing.png -p "make it a drawing" -d flux-klein-4b`*

## Features

- **Zero dependencies**: Pure C implementation, works standalone. BLAS optional for ~30x speedup (Apple Accelerate on macOS, OpenBLAS on Linux)
- **GPU acceleration**: CUDA on NVIDIA, Metal on Apple Silicon, and ROCm on AMD. Hybrid CUDA accelerates selected FLUX.2 operations on older NVIDIA GPUs.
- **Memory-mapped weights**: Enabled by default to reduce pressure on system RAM. Resident and streamed GPU weights let the device backend adapt to available VRAM.
- **Text-to-image**: Generate images from text prompts
- **Image-to-image**: Transform existing images with Quality and supported FLUX checkpoints
- **Multi-reference**: Combine multiple reference images (e.g., `-i car.png -i beach.png` for "car on beach")
- **Integrated text encoder**: Qwen3 encoder built-in (4B or 8B depending on model, Qwen3-VL 4B for FLUX.3), no external embedding computation needed
- **Memory efficient**: Automatic encoder release after encoding (up to ~16GB freed)
- **Reproducible seeds**: Record the seed, checkpoint, reference encoder, decoder, resolution and schedule. Changing these can change the composition.
- **Terminal image display**: watch the resulting image without leaving your terminal (Ghostty, Kitty, iTerm2, WezTerm, or Konsole).

### Terminal Image Display

![Kitty protocol example](images/kitty-example.png)

Display generated images directly in your terminal with `--show`, or watch the denoising process step-by-step with `--show-steps`:

```bash
# Display final image in terminal (auto-detects Kitty/Ghostty/iTerm2/WezTerm/Konsole)
./iris -d flux-klein-4b -p "a cute robot" -o robot.png --show

# Display each denoising step (slower, but interesting to watch)
./iris -d flux-klein-4b -p "a cute robot" -o robot.png --show-steps
```

Requires a terminal supporting the [Kitty graphics protocol](https://sw.kovidgoyal.net/kitty/graphics-protocol/) (such as [Kitty](https://sw.kovidgoyal.net/kitty/) or [Ghostty](https://ghostty.org/)), the iTerm2 inline image protocol ([iTerm2](https://iterm2.com/), [WezTerm](https://wezfurlong.org/wezterm/)), or [Konsole](https://konsole.kde.org/). Terminal type is auto-detected from environment variables.

Use `--zoom N` to adjust the display size (default: 2 for Retina displays, use 1 for non-HiDPI screens).

### Saving intermediate images

To keep the early versions of an image, add `--save-predictions`. This
works in a plain terminal, including over SSH. For example, try the
railway poster from the [preview experiment](docs/encoder-and-vae.md#predicted-previews-during-four-step-quality-sampling).

```bash
./iris -d iris-lite-quality --seed 246 -W 512 -H 512 --steps 4 \
  -p "A quiet railway station at sunrise in a hand-painted European travel poster. A small cream building with a dark green roof stands on the left side of the tracks. A red passenger train approaches from the right, with a trail of white steam against distant blue mountains. Long shadows stretch across the empty platform. The palette is warm ochre, brick red and muted turquoise, with crisp silhouettes and subtle paper grain. A large round clock hangs under the roof. In the foreground, a single yellow suitcase sits beside a black cat." \
  --save-predictions -o poster.png
```

The first three predictions appear beside the final `poster.png` as
`poster-prediction-1.png`, `poster-prediction-2.png` and
`poster-prediction-3.png`. Each PNG includes the seed. Pick a new output
name to keep earlier runs.

| What to inspect | Display in a graphics terminal | Save beside the output |
|---|---|---|
| Current image after each denoising step, including remaining noise | `--show-steps` | `--save-steps` → `poster-step-1.png`, … |
| Estimate of the finished image using this step's velocity | `--show-predictions` | `--save-predictions` → `poster-prediction-1.png`, … |

Combine any of these flags. Displaying and saving the same preview uses
one decode. Use `--show` for the final image. Previews add decoding time
and leave the sampling schedule unchanged. In the two Quality examples,
step 1 showed the composition and step 2 gave a better sense of the
finished image. Faces and small objects still changed.

Predictions work with multi-step FLUX.2 models, including Quality and
original Klein checkpoints, for generation and single- or multi-reference
edits. Fast has only one step. Z-Image and FLUX.3 support the existing
step view. No previews are generated by default.

## Usage

### Progressive resolution

For a large image, start denoising at half the requested width and
height, then let the transformer add detail at higher resolution.
Native generation at the requested size remains the default.

```bash
./iris -d iris-lite-quality --progressive balanced -W 1024 -H 1024 \
  -p "A red fox on a mossy log" --seed 4357 -o fox.png
```

| Mode | Width at each step for a 1024×1024 image | When to try it |
|---|---|---|
| `--progressive balanced` | 512 → 512 → 768 → 1024 | Faster drafts and general use |
| `--progressive refined` | 512 → 512 → 1024 → 1024 | Two passes at full size for fine detail |

Both use **four steps** on Iris Lite Quality or the original distilled
FLUX.2 Klein 4B. Leave `--steps` unset or choose 4. Select one schedule
per run. Fast, base models and external noise inputs are unsupported.
Rectangular images scale both dimensions, rounding each intermediate
size to the nearest multiple of 16. In edits, only the target changes
size during sampling. References keep their encoded dimensions.

On the [2 GiB MX330](docs/mx330-baseline-and-setup.md#progressive-preset-integration),
the two modes took about 44 and 56 seconds with a saved prompt at 1024×1024.
The final step still needs full-resolution memory. Faces, text and
composition can change even at the same seed. To enlarge an existing
image, use [2× upscaling](#upscaling). Combining both options doubles
the requested dimensions after generation.

Clean predictions use the size of the step just evaluated. Ordinary
step images show the updated latent at the next step's size.
In C, set `iris_params.schedule` to `IRIS_SCHEDULE_PROGRESSIVE_BALANCED`
or `IRIS_SCHEDULE_PROGRESSIVE_REFINED`.

#### Choose a finish after the preview

Use `--progressive preview` to see the clean prediction after step 2
before spending time on the two larger steps.

```bash
./iris -d iris-lite-quality --progressive preview -W 1024 -H 1024 \
  -p "A red fox on a mossy log" --seed 4357 -o fox.png
```

Iris shows the 512×512 prediction inline or prints a temporary PNG path.
Open it while Iris waits, then type a letter and press Enter.
On WSL, you can paste the path into `wslpath -w /tmp/.../preview.png`
in another WSL terminal and open the resulting path in Windows.

| Key | Action |
|---|---|
| `b` | Finish at 768 then 1024 (balanced). |
| `r` | Finish with two steps at 1024 (refined). |
| `s` | Use the preview as the output and skip both remaining steps. |
| `d` | Discard this run and leave the output path untouched. |

Both finishes reuse steps 1 and 2. Keep the process running while you
decide. The temporary file goes away after your choice. Use
`--save-predictions` to keep predictions even if you discard the run.
An explicit `--upscale` also applies to an output kept with `s`.
On the [MX330](docs/mx330-baseline-and-setup.md#choosing-a-progressive-finish),
the preview took about 11 seconds with saved text and warm weights.
Fresh prompts also need text encoding.

In the interactive CLI, use `!progressive preview` and enter a prompt
or try `!explore 3 a red fox on a mossy log` to review three seeds with
one text encoding. Kept previews and completed images become numbered
references. Use `!save fox.png` to copy the latest one. Discarding a
seed leaves the previous selection intact.

Library clients can register `iris_set_progressive_callback` and use
`IRIS_SCHEDULE_PROGRESSIVE_PREVIEW`. The callback receives the borrowed
step-2 prediction in place of the ordinary prediction callback for that
step. Return either finish preset or decode the preview and return zero
to stop. A stopped generation returns `NULL`.

### Upscaling

Use `--upscale fast` for a quick Lanczos enlargement or `--upscale quality`
for sharper texture with the original colors. Both double each dimension.
The upscaler is independent of the generation model. Without the flag,
output stays at the generated size.

To enlarge a saved image, supply one input and an output path. This
works offline without loading a diffusion model.

```bash
./iris --upscale fast -i draft.png -o preview.png

# Install once for Quality upscaling
./download_model.sh x2plus
./iris --upscale quality -i draft.png -o final.png
```

Quality runs [Real-ESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md)
and transfers its fine brightness changes to a Lanczos enlargement.
The [color-preserving blend](docs/mx330-baseline-and-setup.md#lanczos-color-with-x2plus-detail)
protects highlights and shadows automatically. The model can invent fine
details or smooth grain. Try Fast when preserving texture matters more.

To generate at 512×512 and save at 1024×1024 in one command, add
`--upscale quality` to the generation command. The same flag works for
edits. Only the enlarged final image is saved. To keep both sizes,
generate first and upscale the saved PNG separately.

```bash
./iris -d iris-lite-quality -p "a red sailboat off the Amalfi coast" \
  -W 512 -H 512 --upscale quality -o sailboat.png
```

Add `--upscale-previews` to any step or prediction display/save option
to double just the intermediate images with Lanczos. For example,
`--save-predictions --upscale-previews` leaves the final size unchanged.
You can combine it with either final upscaler.

Quality uses CUDA on either CUDA build when the workspace fits,
with CPU fallback. On the [2 GiB MX330](docs/mx330-baseline-and-setup.md#packing-3x3-neighborhoods-on-cuda),
enlarging a saved 512×512 image to 1024×1024 took about 8 seconds
at 267 MiB sampled VRAM. Other builds use the CPU for x2plus, which
can be slow. See [memory limits](docs/mx330-baseline-and-setup.md#integrated-2x-upscaling).

### Text-to-Image

```bash
./iris -d flux-klein-4b -p "A fluffy orange cat sitting on a windowsill" -o cat.png
```

### Image-to-Image

Transform an existing image based on a prompt:

```bash
./iris -d flux-klein-4b -p "oil painting style" -i photo.png -o painting.png
```

FLUX.2 uses **in-context conditioning** for image-to-image generation. Unlike traditional approaches that add noise to the input image, FLUX.2 passes the reference image as additional tokens that the model can attend to during generation. This means:

- The model "sees" your input image and uses it as a reference
- The prompt describes what you want the output to look like
- Results tend to preserve the composition while applying the described transformation

**Tips for good results:**
- Use descriptive prompts that describe the desired output, not instructions
- Good: `"oil painting of a woman with sunglasses, impressionist style"`
- Less good: `"make it an oil painting"` (instructional prompts may work less well)

**Higher-resolution image-to-image generation.** Use a smaller image as a reference for a new generation at the desired output size.

```bash
./iris -d flux-klein-4b -i small.png -W 1024 -H 1024 -o big.png -p "Create an exact copy of the input image."
```

This runs diffusion at the larger size and can change composition and details. To keep the composition of a finished image, use [2× upscaling](#upscaling).

### Multi-Reference Generation

Combine elements from multiple reference images:

```bash
./iris -d flux-klein-4b -i car.png -i beach.png -p "a sports car on the beach" -o result.png
```

Each reference image is encoded separately and passed to the transformer with different positional embeddings (T=10, T=20, T=30, ...). The model attends to all references during generation, allowing it to combine elements from each.

**Example:**
- Reference 1: A red sports car
- Reference 2: A tropical beach with palm trees
- Prompt: "combine the two images"
- Result: A red sports car on a tropical beach

You can specify up to 16 reference images with multiple `-i` flags. The prompt guides how the references are combined.

### Interactive CLI Mode

Start without `-p` to enter interactive mode:

```bash
./iris -d flux-klein-4b
```

Generate images by typing prompts. Each image gets a `$N` reference ID:

```
iris> a red sports car
Done -> /tmp/iris-.../image-0001.png (ref $1)

iris> a tropical beach
Done -> /tmp/iris-.../image-0002.png (ref $2)

iris> $1 $2 combine them
Generating 256x256 (multi-ref, 2 images)...
Done -> /tmp/iris-.../image-0003.png (ref $3)
```

**Prompt syntax:**
- `prompt` - text-to-image
- `512x512 prompt` - set size inline
- `$ prompt` - img2img with last image
- `$N prompt` - img2img with reference $N
- `$1 $3 prompt` - multi-reference (combine images)

For several edits of the same photo, use `!load photo.png` and repeat its
number, for example `$1 change the coat to red` followed by `$1 change the
coat to blue`. The interactive FLUX.2 session reuses the reference
encoding when the prepared pixels and dimensions match. It keeps up to
four references within 8 MiB of RAM. A new image selected with `$`
usually needs its own encoding. The cache ends with the session.

Library clients can opt in with `iris_set_reference_cache(ctx, 1)`.
Use `iris_set_reference_cache(ctx, 0)` to clear and disable it. One-shot
commands keep the cache off.

Toggle previews with `!show-steps`, `!show-predictions`, `!save-steps`
and `!save-predictions`. The corresponding command-line flags also work
when starting a session. Saved previews go into the current directory
under a session-specific name such as `iris-a1b2c3-0001-prediction-1.png`.
`!save` and `$` still refer to the final image. Use `!load` to make any
saved preview a new reference.

Use `!upscale fast` or `!upscale quality` to enlarge the most recent
image, including one opened with `!load`. The result gets a new reference
number and becomes the target of `!save` and `$`. The previous reference
and your generation dimensions stay available. Toggle Lanczos enlargement
of intermediate images with `!upscale-previews`.

For [three-step Quality presets](#three-step-quality-presets), use
`!steps 3`, then `!composition` or `!detail`. Repeat the active command
to return to the default schedule. Changing the step count away from
three also clears the preset. The session honors startup step and
schedule flags, including `--steps 3 --composition`.

For [progressive resolution](#progressive-resolution), set `!size 1024x1024`
and `!steps 4`, then use `!progressive balanced`, `!progressive refined`
or [`!progressive preview`](#choose-a-finish-after-the-preview).
Use `!progressive off` to restore the default schedule. Changing away
from four steps also clears the progressive preset.

Use `!encoder original` to switch to the original FLUX.2 reference encoder
mid-session (for example, before small in-place lettering or a multi-pass edit
chain), or `!encoder taef2` / `!encoder auto` to switch back. Changing the
active encoder clears cached reference latents.

**Commands:** `!help`, `!save`, `!load`, `!seed`, `!size`, `!steps`, `!encoder`, `!guidance`, `!linear`, `!power`, `!composition`, `!detail`, `!progressive`, `!explore`, `!show`, `!quit`

### Command Line Options

**Required:**
```
-d, --dir PATH        Path to model directory
-p, --prompt TEXT     Text prompt for generation
-o, --output PATH     Output image path (.png or .ppm)
```

**Generation options:**
```
-W, --width N         Output width in pixels (default: 256, Fast: 512)
-H, --height N        Output height in pixels (default: 256, Fast: 512)
-s, --steps N         Sampling steps (auto, 1 Fast / 4 Klein / 50 base / 9 zimage / 16 FLUX.3 distilled)
-S, --seed N          Random seed for reproducibility
-g, --guidance N      CFG guidance scale (default: auto, 1.0 distilled / 4.0 base / 0.0 zimage)
    --linear          Use linear timestep schedule (see below)
    --power           Use power curve timestep schedule (see below)
    --power-alpha N   Set power schedule exponent (default: 2.0)
    --composition     Favor four-step framing (Quality --steps 3, experimental)
    --detail          Favor fine texture (Quality --steps 3, experimental)
    --progressive MODE  preview, balanced or refined (distilled Klein 4B, 4 steps)
    --base            Force base model mode (undistilled, CFG enabled)
```

**Image-to-image options:**
```
-i, --input PATH      Reference image (can be specified multiple times)
```

**Output options:**
```
-q, --quiet           Silent mode, no output
-v, --verbose         Show detailed config and timing info
    --show            Display image in terminal (auto-detects Kitty/Ghostty/iTerm2/WezTerm/Konsole)
    --show-steps      Display intermediate denoising steps
    --save-steps      Save intermediate steps as PNGs
    --show-predictions Display FLUX.2 predictions
    --save-predictions Save FLUX.2 predictions as PNGs
    --upscale MODE    Double final dimensions with fast or quality
    --upscale-previews Double shown or saved previews with Lanczos
    --zoom N          Terminal image zoom factor (default: 2 for Retina)
```

**Other options:**
```
-m, --mmap            Memory-mapped weights (default, fastest on MPS)
    --encoder MODE    FLUX.2 reference encoder: auto (default), taef2, original
    --decoder MODE    FLUX.2 output decoder: auto (default), taef2, original
    --no-mmap         Disable mmap, load all weights upfront
    --no-license-info Suppress non-commercial license warning (9B model)
-e, --embeddings PATH Load pre-computed text embeddings (advanced)
    --save-embeddings PATH Save exact FP32 prompt embeddings and exit
    --text-context MODE FLUX.2 prompt length: auto (default), adaptive (distilled 4B), 512
    --cuda-mode MODE  auto (default), device, stream, hybrid or cpu (make cuda)
-h, --help            Show help
```

<a id="flux2-decoder-selection"></a>

### FLUX.2 image encoder and decoder

Iris Lite uses [TAEF2](https://huggingface.co/madebyollin/taef2) by default
to encode edit references and decode final images and step previews.
BF16 and quantized FLUX.2 models use the same policy. Fast remains
text-to-image only. Automatic selection falls back to the original VAE
for either half if its TAEF2 weights are missing or invalid.

Both download scripts install the same file for all FLUX.2 models.
If you already installed the TAEF2 decoder, you have the encoder too.
To add it to an older or manual installation on Linux or WSL,
run either command below. Both verify the [pinned checkpoint](https://huggingface.co/madebyollin/taef2/tree/bd244ebfe4398c84fbf312a2f1c868c676b500e3)
and save it to `${XDG_CACHE_HOME:-$HOME/.cache}/iris-lite/taef2.safetensors`.

```bash
./download_model.sh taef2
# or: python3 download_model.py taef2
```

For a single model, put the same file at `vae/taef2.safetensors` in its
directory instead. A local file takes precedence over the shared cache.
Iris never downloads weights during generation.

TAEF2 saves about 5 s per 512×512 reference in hybrid mode on the MX330 (more
on CPU), but can soften fine textures, distort small lettering in place, or
compound facial drift across repeated chained edits.

- Use `--encoder original` for small in-place text, tight detail
  preservation, or multi-pass edit chains while keeping automatic decoding.
- Use `--decoder original` for the original VAE in both directions.
  An explicit `--encoder` overrides that choice for reference images.
- Use `--encoder taef2` or `--decoder taef2` to require the corresponding
  weights and report an error if unavailable.

With `make cuda`, TAEF2 accelerates encoding and decoding with FP32 CUDA
kernels in both device and hybrid modes. It can process large feature maps
in strips and falls back to the CPU if the workspace cannot fit.
Set `IRIS_CUDA_VAE=0` to run TAEF2 on the CPU. Z-Image and FLUX.3 retain
their original VAEs. See the [encoder](docs/encoder-and-vae.md#taef2-encoder-integration)
and [decoder](docs/encoder-and-vae.md#taef2-integration) checks.

Library callers can use `iris_load_dir()` for automatic selection or
`iris_load_dir_with_vae(dir, encoder, decoder)` for independent choices.
`iris_load_dir_with_decoder(dir, IRIS_DECODER_ORIGINAL)` selects both original
paths. Switch encoders on an open FLUX.2 context with `iris_set_encoder(ctx, encoder)`.
Query them with `iris_encoder_name(ctx)` and `iris_decoder_name(ctx)`.

### Reusing exact prompt embeddings

For distilled models and Z-Image, encode a prompt once and reuse the FP32
embeddings for text-to-image runs. Quality saves 128, 256 or 512 rows
(3.75, 7.5 or 15 MiB) including the chat template and padding. Use `-v`
to see the token count and selected length. Fast uses 48 rows (1.41 MiB).
Keep files separate by model, prompt and length. `-e` uses the saved
length, including older 512-row files. To switch an existing prompt to
512 rows, export a new file with `--text-context 512 --save-embeddings`.

```bash
./iris -d ./flux-klein-4b -p "A red apple on a wooden table" --save-embeddings apple.f32
./iris -d ./flux-klein-4b -e apple.f32 --seed 123 --steps 4 -W 512 -H 512 -o apple.png
```

The export command creates a new file without generating an image. The
file contains raw FP32 rows in the format expected by `-e`.

## Reproducibility

The seed is always printed to stderr, even when random:
```
$ ./iris -d flux-klein-4b -p "a landscape" -o out.png
Seed: 1705612345
...
Saving... out.png 256x256 (0.1s)
```

To reproduce the same image, use the printed seed with the same model,
decoder, text context and generation settings:
```
$ ./iris -d flux-klein-4b -p "a landscape" -o out.png -S 1705612345
```

## PNG Metadata

Generated PNG images include metadata with the seed and model information, so you can always recover the seed even if you didn't save the terminal output:

```bash
# Using exiftool
exiftool image.png | grep iris

# Using Python/PIL
python3 -c "from PIL import Image; print(Image.open('image.png').info)"

# Using ImageMagick
identify -verbose image.png | grep -A1 "Properties:"
```

The following metadata fields are stored:
- `iris:seed` - The random seed used for generation
- `iris:model` - The model used
- `Software` - Program identifier

## Building

See [Quick Start](#quick-start) for the low-memory build options. The inherited Apple Silicon Metal (`make mps`) and AMD ROCm (`make rocm`) targets await runtime validation in the fork. The dependency-free `make generic` target provides a slower CPU fallback.

For ROCm builds, use `OPENBLAS=1` for OpenBLAS on the CPU, `GPU_ARCH` to override the GPU architecture, and `ROCM_HOME` for a non-standard toolkit path.

### CUDA execution modes

`make cuda` targets the build machine's GPU by default. Use `make cuda-portable`
(or `GPU_ARCH=portable`) to build a multi-architecture binary covering all
consumer SMs supported by the installed CUDA toolkit (`sm_61` on CUDA 12 plus
`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120`, and PTX fallback). Set `GPU_ARCH`
to target specific architectures (for example `GPU_ARCH=sm_61` on CUDA 12.4 or
`GPU_ARCH="sm_86 sm_120"`). Set `NVCC` and `CUDA_HOME` for a nonstandard
toolkit location. The build enables OpenBLAS when detected via `pkg-config` or
a compiler link check. Use `OPENBLAS=1` to request it explicitly (recommended
for hybrid execution) or `OPENBLAS=0` for generic CPU kernels.

Start with `auto`. Use `-v` to see Qwen3 placement, FLUX.2 activation
size, memory estimates, resident block counts and any fallback.

```bash
./iris -v -d iris-lite-quality --cuda-mode auto -p "A red apple on a wooden table" \
  -W 512 -H 512 --seed 123 -o apple.png
```

| Mode | Behavior |
|---|---|
| `auto` | Prefer the device backend on compute capability 7.0 and newer (IEEE FP16 on SM 7.x, BF16 on SM 8.0+). Use hybrid on Pascal (SM 6.x) or when a streamed FLUX.2 pass would exceed available VRAM. |
| `device` | Try device execution even if the FLUX.2 memory estimate is too high. Keep the normal residency budget and allocation fallback. |
| `stream` | Stream Qwen3 layers and transformer blocks without retaining them between steps. Shared matrices and activations still use GPU memory. |
| `hybrid` | Keep the CPU pipeline and offload eligible operations to CUDA in a bounded workspace. |
| `cpu` | Disable both CUDA paths. |

Set `IRIS_CUDA_MODE` or call `iris_set_cuda_mode()` to select a mode for the
process (`iris_get_cuda_mode()` and `iris_get_backend_info()` report the
requested mode and active backend). Backend build targets also produce
`libiris.a` with the matching backend objects. The CLI flag takes precedence.
Hardware support and allocation failures can still trigger fallback. Without
usable CUDA, Iris uses the CPU. The model-aware hybrid selection targets
FLUX.2. Z-Image and FLUX.3 retain their own device memory checks.

Qwen3, FLUX.2 and the VAE can use different paths in one generation.
For FLUX.2, Iris counts actual target, reference and padded text rows,
then estimates the shared weights, INT8 expansion space, activations,
temporary blocks and 256 MiB of headroom. It checks again when buffers
need to grow. The first denoising step now includes device weight upload.
Device and hybrid math differ, so a change of path can change the image
for a fixed seed. See the [matched CUDA runs](docs/desktop-cuda.md#unified-cuda-selection).

### CUDA device backend

On NVIDIA GPUs with compute capability 7.0 or newer, the device backend runs
Qwen3, FLUX.2, Z-Image, FLUX.3 and the original VAE on the GPU. Compute
capability 8.0+ (Ampere and newer) uses BF16 inputs with FP32 accumulation and
FlashAttention. Compute capability 7.x (Volta and Turing, such as RTX 20-series,
GTX 16-series and MX450/550) uses IEEE FP16 inputs (clamped to ±65,504) with
FP32 accumulation and tiled cuBLAS attention; uploaded BF16 weights are
converted in place on the GPU and INT8 weights expand directly to FP16.
Set `IRIS_CUDA_FP16=1` to exercise the FP16 device path on newer GPUs. Compact
checkpoints store weights as INT8 with row scales and expand one matrix at a
time. Results can differ slightly between BF16, FP16, and FP32 CPU/hybrid runs.
TAEF2 uses the same FP32 CUDA kernels as hybrid mode and releases its
workspace after each call.

For FLUX.2, the one-shot CLI streams distilled Qwen3 layers. Interactive
sessions and the C API keep Qwen3 across prompts when the full denoiser and
decoder budget also fit. Call `iris_set_text_encoder_cache(ctx, 0)` for a
one-shot library workload or `iris_release_text_encoder(ctx)` to free the
current encoder without changing future caching. The interactive cache of
completed prompt embeddings works independently.

Each streamed Qwen3 layer or FLUX.2 single block uses one of two alternating
slots, with a single-slot fallback. Streamed double blocks reuse one pair of
text and image buffers. The TAEF2 budget scales with output resolution. The
original VAE retains a 2 GiB minimum reserve for block placement. If GPU
decode needs more memory, Iris can evict Qwen3 first and then the transformer.
Use `-v` to see placement and fallback decisions.

### CUDA hybrid offload

Build with `make cuda`. To force hybrid execution, pass `--cuda-mode hybrid`
or set `IRIS_CUDA_MODE=hybrid`. On the [MX330](docs/mx330-baseline-and-setup.md#unified-cuda-on-the-mx330),
use CUDA 12.x and `make cuda GPU_ARCH=sm_61`. Automatic mode already selects
hybrid on this GPU.

Hybrid execution uses CUDA for large projections in the
FLUX.2 pipeline, eligible transformer attention, TAEF2 encoding and decoding,
and large original VAE convolutions. Eligible double blocks keep their
activations on the GPU within each block.

Hybrid execution keeps activations on the GPU across consecutive single blocks by default when the workspace fits. This works with BF16 weights, Quality and Fast. Reference images in ordinary Klein and Quality increase the workspace required. Fast supports text-to-image only. The engine can fall back to one resident block at a time, then to separate CUDA or CPU operations. The verbose log reports completed GPU-resident single-block sequences and peak device workspace.

By default, the [workspace grows on demand](docs/block-residency-and-chaining.md#adaptive-workspace-and-smaller-projection-buffers). Above 640 MiB, the engine checks that CUDA reports at least 192 MiB to spare before growing. It caps the workspace at 1,536 MiB and releases enlarged buffers after final decoding. Other applications can affect available VRAM, especially on WSL. To keep the previous hard limit, set `IRIS_CUDA_OFFLOAD_MIB=640`.

On compute capability 6.0+, Klein 4B and 9B use [tuned attention](docs/block-residency-and-chaining.md#attention-above-4096-tokens) for up to 9,728 combined image, text and reference tokens. Larger sequences use the original tiled attention when it fits. Automatic mode prefers smaller INT8 projection buffers above 1 GiB. The engine can also [decode TAEF2 in strips](docs/encoder-and-vae.md#taef2-decoding-in-strips).

| Setting | Effect |
| --- | --- |
| `IRIS_CUDA_FP16=1` | Forces the SM 7.x IEEE FP16 device path (FP32 accumulation, tiled cuBLAS attention) on SM 8.0+ GPUs for testing. |
| `IRIS_CUDA_OFFLOAD_MIB` | Overrides automatic growth with a fixed workspace limit of 32–2,048 MiB. Leave unset for adaptive sizing. |
| `IRIS_CUDA_OFFLOAD=0` | Disables hybrid offload. Use `--cuda-mode cpu` to disable all CUDA execution in the unified build. |
| `IRIS_CUDA_ATTENTION=0` | Keeps transformer attention on CPU. |
| `IRIS_CUDA_JOINT_ATTENTION=0` | Uses separate double-block operations and keeps joint attention on CPU. |
| `IRIS_CUDA_ATTENTION_PACK_QK=0` | Keeps the original interleaved layout for CUDA attention queries and keys. |
| `IRIS_CUDA_LONG_ATTENTION=0` | Uses the original query tiles and softmax for long sequences on compute capability 6.0+. |
| `IRIS_CUDA_SINGLE_CHAIN=0` | Uses one resident single block at a time when eligible. |
| `IRIS_CUDA_SINGLE_BLOCK=0` | Uses separate operations for single blocks. |
| `IRIS_CUDA_TRANSPOSED_BF16=0` | Keeps the original weight layout for both BF16 single-block projections. On compute capability 6.0+, Klein 4B transposes weights while converting them to FP32 by default at 768 or more combined image, text and reference tokens. |
| `IRIS_CUDA_TRANSPOSED_FUSED=0` | Uses the original INT8 weight layout for the fused QKV/MLP input projection. |
| `IRIS_CUDA_TRANSPOSED_OUTPUT=0` | Uses the original INT8 weight layout for the single-block output projection. |
| `IRIS_CUDA_TRANSPOSED_DOUBLE_MLP=0` | Disables weight transposition for double-block INT8 MLPs. The default uses it on compute capability 6.0+ for Klein 4B streams with at least 512 rows. |
| `IRIS_CUDA_INT8_PANELS=0` | Uses one matrix multiplication per projection while still overlapping uploads and transposes. By default, eligible SM 6.0+ projections start multiplying groups of output channels as weights arrive. |
| `IRIS_CUDA_OVERLAP_UPLOADS=0` | Serializes INT8 uploads and transposes and disables panel multiplication. The default uses a second CUDA stream within the existing workspace. |
| `IRIS_CUDA_VAE=0` | Keeps VAE decoding on CPU. |

### Quantization

Both **Quality** and **Fast** are self-contained **6.87 GiB** compact
INT8 checkpoints. Each packs:
- the first 27 Qwen3 encoder layers (the token table and 189 projections in
  row-wise symmetric INT8 with FP32 scales; normalization weights kept BF16),
- 100 transformer projections (single-block inputs/outputs, double-block MLPs,
  and double-block attention projections) in INT8 with FP32 scales, and
- the original tokenizer and VAE unchanged.

Iris Lite detects compact checkpoints automatically from the weights when
opened with `./iris -d`. Hybrid CUDA keeps Qwen3 activations in FP32 and runs
transformer projections with INT8 kernels where supported. Keep memory
mapping enabled.

To rebuild Quality or Fast from upstream BF16 weights—or hard-link
both models to share the encoder, tokenizer, and VAE (10.66 GiB total)—see
[docs/models.md](docs/models.md). For quantization benchmarks, GGUF/Q4_K
trials, and historical intermediate recipes, see
[docs/quantization.md](docs/quantization.md).

### CPU INT8 projections

On x86-64 OpenBLAS builds with a supported GCC or Clang, Iris selects
AVX-512 VNNI first, then AVX2 with FMA, then FP32 at runtime. Quality and
Fast use the selected path for Qwen3 prompt encoding and for single-block
and double-block projections in the denoiser. Both integer kernels temporarily
quantize activations in groups of 64. The checkpoint stays unchanged,
though the image can change for a given seed. Attention scores and softmax
still use FP32 CPU math. Reusing saved embeddings skips Qwen3 entirely.

Run with `-v` to see the kernel and projection counts. For comparisons,
`IRIS_CPU_INT8=avx2` selects AVX2 on compatible CPUs. `IRIS_CPU_INT8=0`
and the older `IRIS_CPU_VNNI=0` both disable integer projections on CPU.
See the
[AVX2 comparison](docs/mx330-baseline-and-setup.md#avx2-cpu-projections),
[VNNI encoder checks](docs/encoder-and-vae.md#cpu-vnni-integration)
and [VNNI denoiser checks](docs/mx330-baseline-and-setup.md#double-block-vnni-integration).

`make blas` optimizes for the build machine. For distribution, use
`make blas-portable` with a BLAS library compatible with the target CPUs.
This removes the global `-march=native` flag while keeping the specialized
kernels behind runtime checks.

### Automatic CPU threading

On Linux and WSL2, the OpenBLAS CLI selects thread counts when running
FLUX.2 entirely on the CPU. This covers `make blas`, `make blas-portable`
and CUDA builds with OpenBLAS when you select `--cuda-mode cpu` or the
engine falls back to CPU at startup. The `Auto threads` line shows the
settings in use. INT8 projections can use all allowed
logical CPUs, up to 32. General OpenBLAS work and attention workers use
the physical core count. When attention workers run in parallel, each
uses one BLAS thread. The CLI respects CPU affinity and the initial
OpenBLAS thread limit.

Use `--blas-threads 4` to set a single thread count manually. Setting
`OPENBLAS_NUM_THREADS`, `OPENBLAS_DEFAULT_NUM_THREADS`, `GOTO_NUM_THREADS`
or `OMP_NUM_THREADS` also disables automatic selection. The CLI flag takes
precedence. If Linux CPU topology is unavailable, Iris keeps the OpenBLAS
settings. Hybrid and device execution and applications using `libiris.a`
keep their existing threading policy.

Changing the thread count can slightly change the image for a fixed seed.
See the [laptop comparison](docs/mx330-baseline-and-setup.md#low-load-vnni-repeat).

### CPU attention

FLUX.2 BLAS builds process self-attention and joint attention in tiles
of up to 256 query rows. Each row still attends to every key. This
keeps the score buffer small for large images and reference edits,
including on CPUs without INT8 acceleration. On OpenBLAS,
`--blas-threads` also controls the number of attention workers, up to
the number of heads. See the [memory and timing checks](docs/mx330-baseline-and-setup.md#tiled-cpu-attention).

### Build dependencies and utilities

For `make blas` on Linux, install OpenBLAS first:
```bash
# Ubuntu/Debian
sudo apt install libopenblas-dev

# Fedora
sudo dnf install openblas-devel
```

Other targets:
```bash
make clean      # Clean build artifacts
make info       # Show available backends for this platform
```

## Testing

After building Iris Lite, choose the tests for your installation.
The [compact checks](docs/models.md#verification) use Quality and Fast.
The reference tests use the original BF16 `flux-klein-4b` checkpoint.

```bash
make test-compact    # Exercise both compact models
make test-cpu-int8   # Check CPU dispatch, partial tiles and grouped dot products without weights
make test-cpu-conv   # Check tiled BLAS convolution and VAE scratch space without weights
make test-cuda-policy   # Check selection rules without a GPU or weights
make test-cuda-compact  # Compare Quality pixels at 3,072 and 1,280 MiB loader limits (Linux CUDA)
make test-cuda-bf16 MODEL_DIR=flux-klein-4b  # Compare original VAE pixels at 6 and 2 GiB
make test-downloads  # Offline installer checks, no weights or build needed
make test-reference-cache  # Check pixel matching, eviction and ownership without weights
make test        # Compare with original-decoder references
make test-quick  # Run only the quick 64x64 test
make test-predictions  # Test native and progressive FLUX.2 predictions without weights
make test-schedules    # Check three-step and progressive presets without weights
make test-taef2 MODEL_DIR=flux-klein-4b  # CPU encoder and decoder tests with TAEF2 installed
make test-upscale  # Fast and metadata checks, plus Quality if x2plus is installed
make test-cuda-conv  # Check the hybrid CUDA 3×3 convolution without weights
```

The reference PNG tests select `--decoder original` and check mean absolute
pixel difference against the existing tolerance. `make test-taef2` checks
encoder and decoder selection against rectangular NumPy references
without running the transformer.

**Test cases:**
| Test | Size | Steps | Purpose |
|------|------|-------|---------|
| Quick | 64x64 | 2 | Basic txt2img sanity check |
| Full | 512x512 | 4 | Validates txt2img at larger resolution |
| img2img | 256x256 | 4 | Validates image-to-image transformation |
| Z-Image | 256x256 | 2 | Z-Image smoke test (auto-detected) |
| FLUX.3 | 256x256 | 4 | FLUX.3 Klein against the official pipeline (auto-detected) |

You can also run the test script directly for more options:
```bash
python3 run_test.py --help
python3 run_test.py --quick
python3 run_test.py --flux-binary ./iris --model-dir /path/to/model
```

## Model Download

Use `./download_model.sh` with curl or install `huggingface_hub` and use
`python3 download_model.py` for the same downloads.

**Compact INT8 models (recommended for low-memory systems):**
```bash
./download_model.sh lite      # Quality + Fast + shared TAEF2
./download_model.sh quality   # 6.87 GiB, 4 steps, txt2img + edit + multi-ref
./download_model.sh fast      # 6.87 GiB, 1 step, txt2img only (48-token prompt limit)
./download_model.sh taef2     # Image encoder and decoder only
./download_model.sh x2plus    # Optional 2x upscaler, shared across models
# Python example: python3 download_model.py lite
```

For `x2plus`, both commands use the Python 3 standard library.
`python3 download_model.py x2plus` verifies and packs the weights into
`${XDG_CACHE_HOME:-$HOME/.cache}/iris-lite/x2plus.bin`. For a custom
`--output-dir DIR`, set `IRIS_X2PLUS_PATH` to `DIR/x2plus.bin` when
running Iris. The `lite` bundle stays unchanged.

Both scripts verify compact files against `SHA256SUMS`. After an interruption,
rerun the same command to reuse completed files. If you already have one model,
`lite` [shares matching files](docs/models.md#install-alongside-quality)
with the other and downloads only missing or changed files.

**4B Distilled model** (~16GB, fast 4-step inference):
```bash
./download_model.sh 4b
# or: python download_model.py 4b
```

**4B Base model** (~16GB, 50-step inference with CFG, higher quality):
```bash
./download_model.sh 4b-base
# or: python download_model.py 4b-base
```

**9B models** (~30GB, higher quality, non-commercial license):
```bash
# 9B models are gated - require HuggingFace authentication
# 1. Accept the license at https://huggingface.co/black-forest-labs/FLUX.2-klein-9B
# 2. Get a token from https://huggingface.co/settings/tokens
./download_model.sh 9b --token YOUR_TOKEN       # distilled
./download_model.sh 9b-base --token YOUR_TOKEN   # base (CFG, highest quality)
# or: python download_model.py 9b --token YOUR_TOKEN
# You can also set the HF_TOKEN environment variable
```

**Z-Image-Turbo** (~12GB):
```bash
pip install huggingface_hub && python download_model.py zimage-turbo
```

**FLUX.3 Image Klein** (~20GB, FLUX Kommunity License):
```bash
# Gated: accept the license at https://huggingface.co/black-forest-labs/flux-3-image-klein
./download_model.sh flux3 --token YOUR_TOKEN        # distilled
./download_model.sh flux3-base --token YOUR_TOKEN   # base (CFG)
# or: python download_model.py flux3 --token YOUR_TOKEN
```

| Model | Directory | Size | Components |
|-------|-----------|------|------------|
| Quality (INT8) | `./iris-lite-quality` | 6.87 GiB | VAE, INT8 transformer (~3.8 GiB), INT8 Qwen3-4B (~2.9 GiB) |
| Fast (INT8 RDM) | `./iris-lite-fast` | 6.87 GiB | VAE, INT8 RDM transformer (~3.8 GiB), INT8 Qwen3-4B (~2.9 GiB) |
| 4B distilled | `./flux-klein-4b` | ~16GB | VAE, transformer (~8GB), Qwen3-4B (~8GB) |
| 4B base | `./flux-klein-4b-base` | ~16GB | VAE, transformer (~8GB), Qwen3-4B (~8GB) |
| 9B distilled | `./flux-klein-9b` | ~30GB | VAE (~300MB), Transformer (~17GB), Qwen3-8B (~15GB) |
| 9B base | `./flux-klein-9b-base` | ~30GB | VAE (~300MB), Transformer (~17GB), Qwen3-8B (~15GB) |
| Z-Image-Turbo | `./zimage-turbo` | ~12GB | VAE, Transformer (~6B), Qwen3-4B |
| FLUX.3 distilled | `./flux-3-klein` | ~20GB | VAE (~300MB), Transformer (~11GB), Qwen3-VL-4B (~9GB) |
| FLUX.3 base | `./flux-3-klein-base` | ~20GB | VAE (~300MB), Transformer (~11GB), Qwen3-VL-4B (~9GB) |

## How Fast Is It?

On a **GeForce MX330 (2 GiB VRAM)** using hybrid CUDA, four OpenBLAS
threads, and TAEF2 at 512×512 (wall time includes prompt encoding, model
loading, decoding, and PNG output):

| Model | Steps | Fresh prompt | Sampled peak VRAM | Notes |
| --- | ---: | ---: | ---: | --- |
| Fast | 1 | 11.24 s | 345 MiB | Median of 4 prompts |
| Quality | 2 | 25.49 s | 439 MiB | 512 text rows, same 4 prompts (preview) |
| Quality | 4 | 42.74 s | 439 MiB | 512 text rows, portrait repeat |
| Quality | 4 | 31.71 s | 363 MiB | [128 text rows, railway poster](docs/encoder-and-vae.md#adaptive-conditioning-checks), 43.68 s at 512 rows |

File cache, laptop power mode, and background load affect wall time (an
individual Fast integration check ran as slow as 24.09 s). Without TAEF2,
original VAE decoding adds ~10 s per image and raises peak VRAM to 599 MiB.

**Other hardware**
- **Device CUDA on an 8 GiB GPU:** A four-step 1024×1024 FLUX.2 Klein 4B BF16 run completed in 10.7 s reported total time with 6.48 GiB peak sampled VRAM (streamed weights). A 16 GiB RTX 5060 Ti completed the same run in 6.1 s resident.

For the full experiment timeline, see [BENCHMARKS.md](BENCHMARKS.md). For
status, system map, and planned optimizations, see [LOW_MEMORY_ROADMAP.md](LOW_MEMORY_ROADMAP.md).

### Historical upstream Apple Silicon benchmarks

Benchmarks on **Apple M3 Max** (128GB RAM), Flux distilled model (4 steps).

The MPS implementation is faster than the PyTorch optimized pipeline at all resolutions.

| Size | C (MPS) | PyTorch (MPS) |
|------|---------|---------------|
| 256x256 | 5.2s | 11s |
| 512x512 | 7.6s | 13s |
| 1024x1024 | 19s | 25s |

**Notes:**
- All times measured as wall clock, including model loading, no warmup. PyTorch times exclude library import overhead (~5-10s) to be fair.
- The base model is roughly 25x slower (50 steps x 2 passes per step vs 4 steps x 1 pass). It actually produces acceptable results even with 10 steps, so you can tune quality/time. The 25x figure is not exactly accurate because it only covers the denoising steps: text encoding and VAE use the same time for both the models, however such steps are a minor percentage of the generation time.
- The C BLAS backend (CPU) is not shown.
- The `make generic` backend (pure C, no BLAS) is approximately 30x slower than BLAS and not included in benchmarks.
- The fastest implementation for Metal remains [the Draw Things app](https://drawthings.ai/) that can produce a 1024x1024 image in just 14.23 seconds (in the same hardware), however it is worth noting that it uses 6-bit quantized weights, while this implementation uses the official BF16 weights. The 6-bit quantization used by Draw Things provides both a big memory win and a moderate speed advantage (not nearly as much as it could in an LLM, where causal attention is dominated by memory bandwidth); if we account for this, the performance is comparable.

### Upstream FLUX.3 and other GPU timings

FLUX.3 Image Klein distilled, default 16 steps, wall clock including model
loading:

| Size | Apple M5 Max (MPS) | NVIDIA GB10 (CUDA) | AMD Strix Halo, Radeon 8060S (ROCm) |
|------|--------------------|--------------------|--------------------------------------|
| 256x256 | 3.4s | 4.8s | 5.8s |
| 512x512 | 5.3s | 6.2s | 9.7s |
| 1024x1024 | 16.2s | 14.0s | 31.9s |

FLUX.2 Klein 4B distilled, 4 steps, 1024x1024, wall clock including model
loading: Apple M5 Max 6.2s, NVIDIA GB10 6.1s, AMD Strix Halo 9.1s.
Z-Image-Turbo, 8 NFE, 1024x1024: Apple M5 Max 16.1s, NVIDIA GB10 13.0s, AMD Strix Halo
23.3s.

Most of the time at small sizes is model loading (uploading the weights).

### Community Benchmarks

The following timings for 512x512 generation (Flux distilled model, 4 steps) were reported by users. They can serve as a rough indication of the performance you could expect, but results vary widely depending on the hardware, Metal availability (the code is heavily optimized for Apple Silicon via MPS), and whether BLAS acceleration is used on CPU.

| Hardware | Backend | 512x512 |
|----------|---------|---------|
| M3 Ultra | MPS | 4.5s |
| M3 Max | MPS | 7.6s |
| MacBook Pro M4 | MPS | 19s |
| MacBook Pro M1 Max | MPS | 39.9s |
| Apple M1 Pro | MPS | 42.4s |
| AMD Ryzen 7800X3D | BLAS | 47.8s |
| Intel i5-1135G7 | BLAS | 218s |

## Resolution Limits

**Maximum resolution**: The engine caps each dimension at 1792 pixels.
Available memory and model quality can limit practical sizes. Start
with 512×512 for Fast.

**Minimum resolution**: 64x64 pixels.

Use dimensions divisible by 16. FLUX.2 downsamples by 8 in the VAE,
then packs 2×2 latent patches into transformer tokens.

## Model Architecture

### FLUX.2 Klein

All Flux models share the same rectified flow transformer architecture, differing only in dimensions:

| Component | 4B | 9B |
|-----------|-----|-----|
| Transformer hidden | 3072 | 4096 |
| Attention heads | 24 | 32 |
| Head dim | 128 | 128 |
| Double blocks | 5 | 8 |
| Single blocks | 20 | 24 |
| Text Encoder | Qwen3-4B (2560 hidden, 36 layers) | Qwen3-8B (4096 hidden, 36 layers) |
| VAE | AutoencoderKLFlux2, 32 latent channels, 128 values per packed patch | Same |

Architecture dimensions are read automatically from the model's config JSON files at load time.

The distilled and base variants differ in inference:

| | Distilled | Base |
|---|-----------|------|
| Steps | 4 for ordinary Klein, 1 for Fast | 50 (default) |
| CFG guidance | 1.0 (none) | 4.0 (default) |
| Passes per step | 1 | 2 (conditioned + unconditioned) |

The model type (distilled vs base, 4B vs 9B) is autodetected from the model directory. Use `--base` to force base model mode if autodetection fails.

**Classifier-Free Guidance (CFG)**: The base model runs the transformer twice per step -- once with an empty prompt (unconditioned) and once with the real prompt (conditioned). The final velocity is `v = v_uncond + guidance * (v_cond - v_uncond)`. This makes each step ~2x slower than the distilled model, and the base model needs ~12x more steps, making it roughly 25x slower overall.

### Z-Image-Turbo

Z-Image-Turbo uses an S3-DiT single-stream architecture with noise and context refiners:

| Component | Z-Image-Turbo |
|-----------|---------------|
| Transformer dim | 3840 |
| Attention heads | 30 |
| Head dim | 128 |
| Main layers | 30 |
| Refiner layers | 2 (noise) + 2 (context) |
| Text Encoder | Qwen3-4B (hidden_states[-2]) |
| VAE | 16 latent channels, patch_size=2 |

### FLUX.3 Image Klein

FLUX.3 processes three token modes (text, image, reference images): each first goes through its own blocks, attending only within the mode, then all of them are joined for the shared blocks:

| Component | FLUX.3 Image Klein |
|-----------|--------------------|
| Transformer hidden | 3072 |
| Attention heads | 24 (head dim 128) |
| Per-mode blocks | 5 per mode (separate weights for text, image, references) |
| Joint blocks | 28 over `[TEXT, IMAGE, REFS]` |
| Block | parallel attention + SwiGLU FFN, one gated residual |
| RoPE | 4 axes (t, h, w, l) x 32 dims, theta 10000, image positions scaled by 0.5 |
| Text Encoder | Qwen3-VL-4B text model, hidden_states[4, 8, ..., 32] concatenated (20480 dims) |
| VAE | Same as FLUX.2 |

Image tokens are modulated by the timestep, text and reference tokens by timestep 0. The distilled checkpoint is a flow map: every step is also told the timestep it jumps to. The prompt is padded to a multiple of 80 tokens and the transformer attends to the padding too, so the padding is part of the model recipe.

## Timestep Schedules

Each model family has its own default schedule. The general alternatives
(`--linear`, `--power`, `--sigmoid`, `--flowmatch`) work across models.

### Flux Distilled (4B / 9B)

Quality and the original distilled Klein models use four steps by default.
For quicker drafts, try `--steps 2` or `--steps 3` with the default
schedule. Fast uses a transformer distilled separately for one step.
Setting `--steps 1` on Quality does not reproduce Fast.

#### Three-step Quality presets

Iris Lite Quality supports two experimental schedules with `--steps 3`.
Choose one preset per run. Omit both for the usual three-step schedule.

| Option | Use it to | What changes |
|---|---|---|
| `--composition` | Preview the framing of a four-step image with the same seed | Moves the second evaluation to the four-step schedule's second time |
| `--detail` | Try stronger texture in a finished three-step image | Moves the last evaluation to the four-step schedule's last time |

```bash
./iris -d iris-lite-quality --steps 3 --composition -W 512 -H 512 \
  -p "A red fox on a mossy log" --seed 4357 -o composition.png
./iris -d iris-lite-quality --steps 3 --detail -W 512 -H 512 \
  -p "A red fox on a mossy log" --seed 4357 -o detail.png
```

Both use three full transformer evaluations. In [four 512×512 trials](docs/mx330-baseline-and-setup.md#three-step-schedules-for-previews-and-finished-images),
`--composition` tracked the four-step layout more closely. Faces and text
can still change. `--detail` increased local contrast but sometimes added
objects. The presets also apply to Quality edits, where visual fidelity
is still untested. For previews during a four-step run, use
[`--show-predictions` or `--save-predictions`](#saving-intermediate-images).
A three-step output cannot be resumed as the fourth step.

In C, set `params.num_steps = 3` and `params.schedule` to
`IRIS_SCHEDULE_COMPOSITION` or `IRIS_SCHEDULE_DETAIL`.
`iris_validate_schedule(ctx, &params)` returns zero for a compatible
schedule. Generation checks this automatically.

### Flux Base (4B-base / 9B-base)

The base models default to the same shifted sigmoid schedule. At 50 steps it works very well, but 50 steps is slow. For quick tests, **10 steps** already produce decent results.

The shifted sigmoid can look extremely unbalanced at low step counts -- for example at 10 steps, the first 5 steps cover only 12% of the denoising trajectory while the last 5 cover 88%. The `--linear` flag switches to a uniform schedule where each step covers an equal portion of the trajectory, which sometimes produces more realistic results at reduced step counts. The `--power` flag provides a middle ground: a power curve (`t = 1 - (i/n)^a`) that is denser at the start and sparser at the end, but less extreme than the shifted sigmoid. The default exponent is 2.0 (quadratic); use `--power-alpha` to adjust it (1.0 = linear, higher = more front-loaded).

```bash
# Base model, 10 steps with default schedule
./iris -d flux-klein-4b-base -p "a cat" -o cat.png -s 10

# Base model with linear schedule
./iris -d flux-klein-4b-base -p "a cat" -o cat.png -s 10 --linear

# Base model with power schedule (quadratic by default)
./iris -d flux-klein-4b-base -p "a cat" -o cat.png -s 10 --power

# Power schedule with custom exponent
./iris -d flux-klein-4b-base -p "a cat" -o cat.png -s 10 --power-alpha 1.5
```

### Z-Image-Turbo

Z-Image-Turbo uses the official diffusers **FlowMatch Euler** schedule by default (static shift). The default is 8 NFE (9 scheduler values, with the terminal sigma at 0 making the last step a no-op).

For quick tests, **4 steps with `--linear`** works well and is twice as fast as the default:

```bash
# Default schedule (8 NFE)
./iris -d zimage-turbo -p "a fish" -o fish.png

# Quick test: 4 steps with linear schedule
./iris -d zimage-turbo -p "a fish" -o fish.png -s 4 --linear
```

### FLUX.3 Image Klein

FLUX.3 uses FlowMatch Euler with a large static shift (6.93), which keeps the noise level high for most of the run. The distilled model defaults to 16 steps but was trained for 4 to 16, so fewer steps are a valid speed/quality trade-off:

```bash
./iris -d flux-3-klein -p "a fish" -o fish.png          # 16 steps
./iris -d flux-3-klein -p "a fish" -o fish.png -s 4     # 4x faster
```

### Cross-model schedules

You can use any schedule with any model via `--sigmoid` and `--flowmatch`:

```bash
# Flux base with Z-Image's FlowMatch schedule
./iris -d flux-klein-4b-base -p "a cat" -o cat.png -s 10 --flowmatch

# Z-Image with Flux's shifted sigmoid schedule
./iris -d zimage-turbo -p "a fish" -o fish.png --sigmoid
```

This is not really useful with the Flux distilled models, but is interesting with both the base models of Flux and with Z-Image Turbo, even if it is a distilled model: the 9 steps training gives it enough flexibility, and other schedulers may be interesting especially at reduced steps count (quick preview).

### Interactive mode

In interactive CLI mode, toggle schedules with `!linear`, `!power [alpha]`, `!sigmoid`, or `!flowmatch`.

If you have a terminal supporting the iTerm2 or Kitty terminal graphics protocols, it is strongly suggested to test the different schedulers with `--show` and `--show-steps` options. It is quite an experience to see the denoising process happening in different ways.

## Memory Requirements

Measured figures below are process peak RSS at **512×512** with mmap enabled
on the MX330 laptop (WSL2, hybrid CUDA). They exclude the operating
system, other apps, and GPU memory. Model size on disk and peak RAM are
different measurements.

### FLUX.2 Klein 4B (Quality, Fast, and BF16)

| Checkpoint | Text encoding phase | Full run (with TAEF2) | Full run (original VAE) |
| --- | --- | --- | --- |
| **Fast** (INT8, 1 step) | — (48 rows) | ~4.15 GiB | — |
| **Quality** (INT8, 4 steps) | ~3.21 GiB | ~4.19 GiB | ~4.50 GiB |
| **Original BF16** (4 steps, pre-compact baseline) | ~5.79 GiB (mapped lookup) | — | ~10.63 GiB |

With `--no-mmap` on an original BF16 4B model, expect roughly **16 GiB+** of
host RAM when keeping all weights resident upfront. Larger images, editing
references, and uncompressed weights raise memory requirements further.
Fast uses the same encoder and VAE sizes as Quality with a shorter
48-token text context.

### 9B model

With mmap (default):

| Phase | Memory |
|-------|--------|
| Text encoding | ~3-4GB (larger layers loaded on-demand) |
| Diffusion | ~2-3GB (more/larger blocks loaded on-demand) |
| Peak | ~8-10GB |

With `--no-mmap` (all weights in RAM):

| Phase | Memory |
|-------|--------|
| Text encoding | ~15GB (Qwen3-8B encoder weights) |
| Diffusion | ~17GB (transformer ~17GB + VAE ~300MB + activations) |
| Peak | ~32GB (if encoder not released) |

The text encoder is automatically released after encoding, reducing peak memory during diffusion. If you generate multiple images with different prompts, the encoder reloads automatically.

## Memory-Mapped Weights (Default)

Memory mapping is enabled by default. Use `--no-mmap` to disable it and load
uncompressed weights upfront.

```bash
./iris -d flux-klein-4b -p "A cat" --seed 42 -o mapped.png
./iris -d flux-klein-4b -p "A cat" --seed 42 -o loaded.png --no-mmap
```

**How it works:** Instead of copying an entire checkpoint into RAM at startup,
Iris Lite maps the Safetensors files and reads only the pages needed for each
layer or block:

- **Qwen3 text encoder:** Only the prompt's token embedding rows are converted
  to FP32 (avoiding the full 1.48 GiB table), and layers are processed on
  demand. Quality and Fast further shrink the encoder to 27 INT8 layers.
- **FLUX.2 transformer:** Shared projections and modulation matrices stay
  mapped instead of being duplicated in private buffers, and Linux calls
  `madvise(MADV_DONTNEED)` after sampling so clean transformer pages can be
  reclaimed before final VAE decoding.

Leave mapping enabled for Quality and Fast—compact checkpoints stay mapped
even when `--no-mmap` is passed.

**Performance varies by backend:**

- **MPS, CUDA, ROCm:** BF16 transformer weights can be uploaded directly from
  memory-mapped files. On CUDA and ROCm, the transformer uploads weights once
  when memory permits and streams blocks when necessary. Z-Image accepts the
  standard weight index and the `.index.bf16.json` variant.

- **BLAS (CPU):** mmap is **slightly slower** but uses much less RAM. BLAS requires f32 weights, so each block must be converted from bf16->f32 on every step (25 blocks x 4 steps = 100 conversions). With `--no-mmap`, this conversion happens once at startup. **Recommendation:** If you have 32GB+ RAM and use BLAS, try `--no-mmap` for faster inference. If RAM is limited, mmap lets you run at all.

- **Generic (pure C):** Same tradeoffs as BLAS, but slower overall.

## C Library API

The library can be integrated into your own C/C++ projects. Link against `libiris.a` and include `iris.h`.

### Text-to-Image Generation

Here's a complete program that generates an image from a text prompt:

```c
#include "iris.h"
#include <stdio.h>

int main(void) {
    /* Load the model. This loads VAE, transformer, and text encoder. */
    iris_ctx *ctx = iris_load_dir("flux-klein-4b");
    if (!ctx) {
        fprintf(stderr, "Failed to load model: %s\n", iris_get_error());
        return 1;
    }

    /* Configure generation parameters. Start with defaults and customize. */
    iris_params params = IRIS_PARAMS_DEFAULT;
    params.width = 512;
    params.height = 512;
    params.seed = 42;  /* Use -1 for random seed */

    /* Generate the image. This handles text encoding, diffusion, and VAE decode. */
    iris_image *img = iris_generate(ctx, "A fluffy orange cat in a sunbeam", &params);
    if (!img) {
        fprintf(stderr, "Generation failed: %s\n", iris_get_error());
        iris_free(ctx);
        return 1;
    }

    /* Save to file. Format is determined by extension (.png or .ppm). */
    iris_image_save(img, "cat.png");
    printf("Saved cat.png (%dx%d)\n", img->width, img->height);

    /* Clean up */
    iris_image_free(img);
    iris_free(ctx);
    return 0;
}
```

Compile with:
```bash
gcc -o myapp myapp.c -L. -liris -lm -framework Accelerate  # macOS
gcc -o myapp myapp.c -L. -liris -lm -lopenblas              # Linux
```

### Image-to-Image Transformation

Transform an existing image guided by a text prompt using in-context conditioning:

```c
#include "iris.h"
#include <stdio.h>

int main(void) {
    iris_ctx *ctx = iris_load_dir("flux-klein-4b");
    if (!ctx) return 1;

    /* Load the input image */
    iris_image *photo = iris_image_load("photo.png");
    if (!photo) {
        fprintf(stderr, "Failed to load image\n");
        iris_free(ctx);
        return 1;
    }

    /* Set up parameters. Output size defaults to input size. */
    iris_params params = IRIS_PARAMS_DEFAULT;
    params.seed = 123;

    /* Transform the image - describe the desired output */
    iris_image *painting = iris_img2img(ctx, "oil painting of the scene, impressionist style",
                                         photo, &params);
    iris_image_free(photo);  /* Done with input */

    if (!painting) {
        fprintf(stderr, "Transformation failed: %s\n", iris_get_error());
        iris_free(ctx);
        return 1;
    }

    iris_image_save(painting, "painting.png");
    printf("Saved painting.png\n");

    iris_image_free(painting);
    iris_free(ctx);
    return 0;
}
```

### Generating Multiple Images

When generating multiple images with different seeds but the same prompt, you can avoid reloading the text encoder:

```c
iris_ctx *ctx = iris_load_dir("flux-klein-4b");
iris_params params = IRIS_PARAMS_DEFAULT;
params.width = 256;
params.height = 256;

/* Generate 5 variations with different seeds */
for (int i = 0; i < 5; i++) {
    iris_set_seed(1000 + i);

    iris_image *img = iris_generate(ctx, "A mountain landscape at sunset", &params);

    char filename[64];
    snprintf(filename, sizeof(filename), "landscape_%d.png", i);
    iris_image_save(img, filename);
    iris_image_free(img);
}

iris_free(ctx);
```

Note: The text encoder (~8GB) is automatically released after the first generation to save memory. It reloads automatically if you use a different prompt.

### Error Handling

All functions that can fail return NULL on error. Use `iris_get_error()` to get a description:

```c
iris_ctx *ctx = iris_load_dir("nonexistent-model");
if (!ctx) {
    fprintf(stderr, "Error: %s\n", iris_get_error());
    /* Prints something like: "Failed to load VAE - cannot generate images" */
    return 1;
}
```

### API Reference

**Core functions:**
```c
iris_ctx *iris_load_dir(const char *model_dir);   /* Load model, returns NULL on error */
void iris_free(iris_ctx *ctx);                     /* Free all resources */

iris_image *iris_generate(iris_ctx *ctx, const char *prompt, const iris_params *params);
iris_image *iris_img2img(iris_ctx *ctx, const char *prompt, const iris_image *input,
                          const iris_params *params);
```

**Image handling:**
```c
iris_image *iris_image_load(const char *path);     /* Load PNG, JPEG, or PPM */
int iris_image_save(const iris_image *img, const char *path);  /* 0=success, -1=error */
int iris_image_save_with_seed(const iris_image *img, const char *path, int64_t seed);  /* Save with metadata */
iris_image *iris_image_resize(const iris_image *img, int new_w, int new_h);
void iris_image_free(iris_image *img);
```

**Utilities:**
```c
void iris_set_seed(int64_t seed);                  /* Set RNG seed for reproducibility */
const char *iris_get_error(void);                  /* Get last error message */
void iris_release_text_encoder(iris_ctx *ctx);     /* Manually free ~8GB (optional) */
int iris_is_distilled(iris_ctx *ctx);              /* 1 = distilled, 0 = base */
void iris_set_base_mode(iris_ctx *ctx);            /* Force base model mode */
```

### Parameters

```c
enum {
    IRIS_SCHEDULE_DEFAULT   = 0,
    IRIS_SCHEDULE_LINEAR    = 1,
    IRIS_SCHEDULE_POWER     = 2,
    IRIS_SCHEDULE_SIGMOID   = 3,  /* Flux shifted sigmoid */
    IRIS_SCHEDULE_FLOWMATCH = 4,  /* Z-Image FlowMatch Euler */
};

typedef struct {
    int width;              /* Output width (default: 256) */
    int height;             /* Output height (default: 256) */
    int num_steps;          /* 0 = checkpoint default (1 Fast, 4 Klein, 50 base, 9 zimage, 16 FLUX.3) */
    int64_t seed;           /* Random seed (-1 for random) */
    float guidance;         /* CFG guidance scale (0 = auto from model type) */
    int schedule;           /* Schedule type (IRIS_SCHEDULE_*) */
    float power_alpha;      /* Exponent for power schedule (default: 2.0) */
} iris_params;

/* Initialize with sensible defaults (auto steps and guidance from model type) */
#define IRIS_PARAMS_DEFAULT { IRIS_DEFAULT_WIDTH, IRIS_DEFAULT_HEIGHT, 0, -1, 0.0f, IRIS_SCHEDULE_DEFAULT, 2.0f }
```

`IRIS_PARAMS_DEFAULT` uses 256×256; set `params.width = params.height = 512`
explicitly for Fast's tested resolution. Query `iris_default_steps(ctx)` for
the checkpoint step count, `iris_is_rdm(ctx)` for Fast, and
`iris_text_rows(ctx)` for the expected FLUX.2 embedding length.

### Capturing predictions without decoding

Register `iris_set_prediction_callback(ctx, callback, user)` before
generation. The callback receives the one-based step, total steps,
a borrowed FP32 latent, its height and width, and the user pointer.
It runs synchronously once per non-final FLUX.2 step. In
[progressive preview mode](#choose-a-finish-after-the-preview), the
finish callback handles step 2 instead. Registration returns `-1`
for unsupported models.

To retain an estimate, copy `IRIS_LATENT_CHANNELS * h * w` floats before
the callback returns. Pass the copy to `iris_decode_latent(ctx, copy, h, w)`
when needed. Each 512×512 prediction occupies 512 KiB. Release the copy
with `free()` and the decoded image with `iris_image_free()`. Clear the
callback with `iris_set_prediction_callback(ctx, NULL, NULL)`.

## Debugging

### Comparing with Python Reference

When debugging img2img issues, the `--debug-py` flag allows you to run the C implementation with exact inputs saved from a Python reference script. This isolates whether differences are due to input preparation (VAE encoding, text encoding, noise generation) or the transformer itself.

**Setup:**

1. Set up the Python environment:
```bash
python -m venv flux_env
source flux_env/bin/activate
pip install torch diffusers transformers safetensors einops huggingface_hub
```

2. Clone the flux2 reference (for the model class):
```bash
git clone https://github.com/black-forest-labs/flux flux2
```

3. Run the Python debug script to save inputs:
```bash
python debug/debug_img2img_compare.py
```

This saves to `/tmp/`:
- `py_noise.bin` - Initial noise tensor
- `py_ref_latent.bin` - VAE-encoded reference image
- `py_text_emb.bin` - Text embeddings from Qwen3

4. Run C with the same inputs:
```bash
./iris -d flux-klein-4b --debug-py -W 256 -H 256 --steps 4 -o /tmp/c_debug.png
```

5. Compare the outputs visually or numerically.

**What this helps diagnose:**
- If C and Python produce identical outputs with identical inputs, any differences in normal operation are due to input preparation (VAE, text encoder, RNG)
- If outputs differ even with identical inputs, the issue is in the transformer or sampling implementation

### Debug Scripts

The `debug/` directory contains Python scripts for comparing C and Python implementations:

- `debug_img2img_compare.py` - Full img2img comparison with step-by-step statistics
- `debug_rope_img2img.py` - Verify RoPE position encoding matches between C and Python

## License

The Iris Lite code is available under the [MIT License](LICENSE).
Quality and Fast include the [Apache License 2.0](models/quality/LICENSE.md).
For other checkpoints, check the license on the corresponding model card.
