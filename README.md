# Iris Lite · Local image generation with limited memory

> [!NOTE]
> Iris Lite makes local image generation practical on laptops and desktops with
> limited RAM or VRAM. It is a fork of [Iris](https://github.com/antirez/iris.c).
> It keeps upstream's C inference engine and uses the GPU when available. On
> discrete GPUs, it keeps model weights resident when there is room and streams
> blocks when memory is tight. On CPU, memory-mapped weights and optional BLAS
> provide a path for machines without a supported GPU.

Start with distilled **FLUX.2 Klein 4B** for low-memory testing. The base variants typically run more denoising steps, and larger checkpoints raise memory and storage demands. Z-Image Turbo BF16 has device CUDA measurements. Full-checkpoint FLUX.3 inference still awaits validation in the fork.

Supported model families:

- **[FLUX.2 Klein](https://bfl.ai/models/flux-2-klein)** (by [Black Forest Labs](https://bfl.ai/)):
  - **4B distilled** (4 steps, auto guidance set to 1, very fast).
  - **[Iris Lite Fast](docs/fast.md)** (one-step Klein 4B RDM, compact INT8, text-to-image).
  - **4B base** (50 steps for max quality, or less. Classifier-Free Diffusion Guidance, much slower but more generation variety).
  - **9B distilled** (4 steps, larger model, higher quality. Non-commercial license).
  - **9B base** (50 steps, CFG, highest quality. Non-commercial license).
- **[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)** (by Tongyi-MAI):
  - **6B** (8 NFE / 9 scheduler steps, no CFG, fast).
- **[FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein)** (by [Black Forest Labs](https://bfl.ai/)):
  - **5.6B distilled** (16 steps by default, trained for 4 to 16, no CFG. FLUX Kommunity License).
  - **5.6B base** (50 steps, CFG. FLUX Kommunity License). Implemented but not tested yet: the weights were not accessible at the time of writing.
  - Text-to-image, editing (`-i image`) and multi-reference generation (`-i` repeated).

Iris Lite provides Metal (Apple), CUDA (NVIDIA), ROCm (AMD), and CPU backends.

## Quick Start

Choose a build for your hardware.

| Hardware | Build | How it uses memory |
| --- | --- | --- |
| CPU-only system or no usable GPU backend | `make blas` | CPU inference with memory-mapped weights. Uses OpenBLAS on Linux and Accelerate on macOS. |
| Older NVIDIA GPU with very little VRAM on Linux or WSL | `make cuda-offload` | Experimental OpenBLAS build that sends eligible FLUX.2 operations to CUDA within a bounded workspace. |
| NVIDIA GPU that can run the device backend | `make cuda` | Runs inference stages on the GPU and streams weights when VRAM is tight. |

On Linux, install a C toolchain and the OpenBLAS development package for the BLAS and hybrid builds (`libopenblas-dev` on Debian or Ubuntu, `openblas-devel` on Fedora). CUDA builds also require a compatible CUDA toolkit with `nvcc` and cuBLAS. See [Building](#building) for target-specific settings.

After building, download the checkpoint and try a 256×256 image. Allow about 16 GB of disk space for the download.

```bash
./download_model.sh 4b
./iris -d flux-klein-4b -p "A red apple on a wooden table" -W 256 -H 256 --seed 42 -o output.png
```

The Python downloader is also available with `python -m pip install huggingface_hub` followed by `python download_model.py 4b`. Use `./iris --help` for CLI options. Start at a small resolution if memory is tight, then increase it as your system allows. Leave memory mapping enabled to reduce pressure on system RAM.

For compact INT8 inference, choose [Quality](docs/quality.md) for generation
and edits or [Fast](docs/fast.md) for one-step text-to-image. Each takes
6.87 GiB. [Installing them together](docs/fast.md#install-alongside-quality)
uses 10.66 GiB with shared files. See [Model Download](#model-download)
for the other checkpoints. [Install TAEF2 once](#flux2-decoder-selection)
to enable faster decoding across your FLUX.2 models.

## Example Output

![Woman with sunglasses](images/woman_with_sunglasses.png)

*Generated with: `./iris -d flux-klein-4b -p "A picture of a woman in 1960 America. Sunglasses. ASA 400 film. Black and White." -W 512 -H 512 -o woman.png`*

### Image-to-Image Example

![antirez to drawing](images/antirez_to_drawing.png)

*Generated with: `./iris -i antirez.png -o antirez_to_drawing.png -p "make it a drawing" -d flux-klein-4b`*

## Features

- **Zero dependencies**: Pure C implementation, works standalone. BLAS optional for ~30x speedup (Apple Accelerate on macOS, OpenBLAS on Linux)
- **GPU acceleration**: CUDA on NVIDIA, Metal on Apple Silicon, and ROCm on AMD. The hybrid CUDA build accelerates selected FLUX.2 operations on older NVIDIA GPUs.
- **Memory-mapped weights**: Enabled by default to reduce pressure on system RAM. Resident and streamed GPU weights let the device backend adapt to available VRAM.
- **Text-to-image**: Generate images from text prompts
- **Image-to-image**: Transform existing images guided by prompts (Flux models)
- **Multi-reference**: Combine multiple reference images (e.g., `-i car.png -i beach.png` for "car on beach")
- **Integrated text encoder**: Qwen3 encoder built-in (4B or 8B depending on model, Qwen3-VL 4B for FLUX.3), no external embedding computation needed
- **Memory efficient**: Automatic encoder release after encoding (up to ~16GB freed)
- **Memory-mapped weights**: Enabled by default. Reduces peak memory from ~16GB to ~4-5GB. Fastest mode on MPS; BLAS users with plenty of RAM may prefer `--no-mmap` for faster inference
- **Size-independent seeds**: Same seed produces similar compositions at different resolutions. Explore at 256x256, then render at 512x512 with the same seed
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

## Usage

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

**Super Resolution:** Since the reference image can be a different size than the output, you can use img2img for upscaling:

```bash
./iris -d flux-klein-4b -i small.png -W 1024 -H 1024 -o big.png -p "Create an exact copy of the input image."
```

The model will generate a higher-resolution version while preserving the composition and details of the input.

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
Done -> /tmp/iris-.../image-0001.png (ref $0)

iris> a tropical beach
Done -> /tmp/iris-.../image-0002.png (ref $1)

iris> $0 $1 combine them
Generating 256x256 (multi-ref, 2 images)...
Done -> /tmp/iris-.../image-0003.png (ref $2)
```

**Prompt syntax:**
- `prompt` - text-to-image
- `512x512 prompt` - set size inline
- `$ prompt` - img2img with last image
- `$N prompt` - img2img with reference $N
- `$0 $3 prompt` - multi-reference (combine images)

**Commands:** `!help`, `!save`, `!load`, `!seed`, `!size`, `!steps`, `!guidance`, `!linear`, `!power`, `!explore`, `!show`, `!quit`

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
    --show-steps      Display each denoising step (slower)
    --zoom N          Terminal image zoom factor (default: 2 for Retina)
```

**Other options:**
```
-m, --mmap            Memory-mapped weights (default, fastest on MPS)
    --decoder MODE    FLUX.2 decoder: auto (default), taef2, original
    --no-mmap         Disable mmap, load all weights upfront
    --no-license-info Suppress non-commercial license warning (9B model)
-e, --embeddings PATH Load pre-computed text embeddings (advanced)
    --save-embeddings PATH Save exact FP32 prompt embeddings and exit
-h, --help            Show help
```

### FLUX.2 decoder selection

The default `--decoder auto` uses [TAEF2](https://huggingface.co/madebyollin/taef2)
when installed. It falls back to the original VAE when TAEF2 is absent
or invalid. Both BF16 and quantized models use this policy. The CLI
prints the selected decoder at startup. Iris never downloads weights
during generation.

Install the 10.7 MB checkpoint once for all FLUX.2 models on Linux or WSL
with the Hugging Face CLI:

```bash
cache="${XDG_CACHE_HOME:-$HOME/.cache}/iris-lite"
hf download madebyollin/taef2 taef2.safetensors \
  --revision bd244ebfe4398c84fbf312a2f1c868c676b500e3 --local-dir "$cache"
echo "701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a  $cache/taef2.safetensors" | sha256sum -c -
```

For a single model, put the same file at `vae/taef2.safetensors` in its
directory instead. A local file takes precedence over the shared cache.
Use `--decoder taef2` to require valid TAEF2 weights, or
`--decoder original` to reproduce original VAE output, including older
generations. TAEF2 can soften fine textures or change brushstrokes.
It affects final images and step previews. Image editing still uses
the original encoder, so retain the original VAE for edits.

On `make cuda-offload`, TAEF2 keeps activations on the GPU when the
workspace fits. It uses the CPU when offload is unavailable, when
`IRIS_CUDA_VAE=0`, and on other builds. Z-Image and FLUX.3 retain
their original decoders. See the [decoder checks](docs/encoder-and-vae.md#taef2-integration).

Library callers can keep `iris_load_dir()` for automatic selection or use
`iris_load_dir_with_decoder(dir, IRIS_DECODER_ORIGINAL)` or
`IRIS_DECODER_TAEF2`. Query the choice with `iris_decoder_name(ctx)`.

### Reusing exact prompt embeddings

For distilled models and Z-Image, encode a prompt once and reuse the FP32
embeddings for text-to-image runs. Use the same model and encoder settings
for export and generation. Quality uses 512 rows (15 MiB) and Fast
uses 48 rows (1.41 MiB). Keep their embedding files separate.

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
decoder and generation settings:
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

### CUDA device backend

`make cuda` targets the build machine's GPU by default. Override the architecture with `GPU_ARCH` when needed. Use `make cuda OPENBLAS=1` to enable OpenBLAS for CPU-side work. If the toolkit is installed outside the default layout, set `NVCC` and `CUDA_HOME` to point to it.

The device backend keeps weights resident when there is room and streams them when memory is tight. Final VAE decoding can release the transformer and retry on the GPU under memory pressure. A subsequent generation reloads the transformer if needed. Run with `-v` to see streaming and decode retry messages.

### CUDA hybrid offload

`make cuda-offload` defaults to `GPU_ARCH=sm_61` for Pascal and needs a Pascal-compatible toolkit such as CUDA 12.4 for that target. It uses CUDA for large projections in the FLUX.2 pipeline, eligible transformer attention, and large VAE decoder convolutions. Eligible double blocks keep their activations on the GPU within each block.

The hybrid build keeps activations on the GPU across consecutive single blocks by default when the workspace fits. This applies to FP32 GEMMs with the original BF16 weights and to eligible INT8 sidecars, for both text-to-image and reference-image generation. Reference tokens increase the workspace required. The engine can fall back to one resident block at a time, then to separate CUDA or CPU operations. The verbose log reports completed GPU-resident single-block sequences and peak device workspace.

| Setting | Effect |
| --- | --- |
| `IRIS_CUDA_OFFLOAD_MIB` | Sets the GPU workspace budget in MiB. Default is 640. |
| `IRIS_CUDA_OFFLOAD=0` | Runs on OpenBLAS alone. Useful for comparing CPU and hybrid runs with the same binary. |
| `IRIS_CUDA_ATTENTION=0` | Keeps transformer attention on CPU. |
| `IRIS_CUDA_JOINT_ATTENTION=0` | Uses separate double-block operations and keeps joint attention on CPU. |
| `IRIS_CUDA_ATTENTION_PACK_QK=0` | Keeps the original interleaved layout for CUDA attention queries and keys. |
| `IRIS_CUDA_LONG_ATTENTION=0` | Uses the original query tiles and softmax for long sequences on compute capability 6.1. |
| `IRIS_CUDA_SINGLE_CHAIN=0` | Uses one resident single block at a time when eligible. |
| `IRIS_CUDA_SINGLE_BLOCK=0` | Uses separate operations for single blocks, including CPU SwiGLU with an INT8 sidecar. |
| `IRIS_CUDA_TRANSPOSED_FUSED=0` | Uses the original INT8 weight layout for the fused QKV/MLP input projection. |
| `IRIS_CUDA_TRANSPOSED_OUTPUT=0` | Uses the original INT8 weight layout for the single-block output projection. |
| `IRIS_CUDA_VAE=0` | Keeps VAE decoding on CPU. |
| `IRIS_CUDA_INT8_WEIGHTS` | Selects an optional INT8 sidecar. See [Quantization](#quantization). |

### Quantization

**Iris Lite Quality v1** is the recommended compact recipe for distilled
FLUX.2 Klein 4B. It includes the INT8 Qwen3 encoder, 100 INT8 transformer
projections, original tokenizer and VAE. If you have the prebuilt folder,
use `./iris -d iris-lite-quality` with the usual generation options. No
sidecar or original model is required for inference.

To reproduce the release from the original Klein 4B directory on Linux or WSL:

```bash
make iris-quantize
python3 pack_flux2_quality.py ./flux-klein-4b ./iris-lite-quality
(cd iris-lite-quality && sha256sum -c SHA256SUMS)
```

See the [source revision and release procedure](docs/quality.md) and
[model card](models/quality/README.md). The following options are useful
for comparing individual quantization choices.

#### Compact transformer with a BF16 encoder

The compact INT8 checkpoint stores quantized projections and their scales
alongside the remaining BF16 weights in the transformer Safetensors file.
It loads through the usual `iris -d` command with the memory-mapped
transformer loader. The `--compact` recipe covers the same 60 projections
as the expanded sidecar. CPU fallback expands one output tile at a time
for FP32 matrix multiplication.

To prepare a standalone Klein 4B model locally, pack the first 27 Qwen3
layers and the compact INT8 transformer. FLUX.2 uses the outputs of
layers 9, 18 and 27 (counting from one). The encoder packer copies the
required BF16 weights exactly and uses only the Python standard library.
The complete model takes about 10.12 GiB. Use a new destination directory.

```bash
make iris-quantize
source_model=./flux-klein-4b
model=./flux-klein-4b-int8
mkdir -p "$model/transformer"
cp -RL "$source_model"/{model_index.json,tokenizer,vae} "$model/"
cp "$source_model/transformer/config.json" "$model/transformer/"
python3 pack_flux2_encoder.py "$source_model/text_encoder" "$model/text_encoder"
./iris-quantize --compact "$model/transformer/diffusion_pytorch_model.safetensors" \
  "$source_model"/transformer/diffusion_pytorch_model*.safetensors
./iris -d "$model" -p "A red apple on a wooden table" -W 512 -H 512 -o output.png
```

The packed encoder is specific to FLUX.2 Klein. Iris Lite also reads the
original Qwen3 shards. With memory mapping enabled, both layouts convert
only the vocabulary rows selected by the prompt to FP32.

#### Optional INT8 Qwen3 encoder

For a 7.22 GiB Klein 4B model, use this encoder command in the recipe
above in place of the lossless packing step. Build `iris-quantize` first.
The packer needs 5.80 GiB of temporary disk space alongside the 2.90 GiB
encoder and creates a new `text_encoder` directory.

```bash
python3 pack_flux2_encoder.py --int8 "$source_model/text_encoder" "$model/text_encoder"
```

Iris Lite detects the encoder from its weights. The token table and attention
and MLP matrices use INT8 storage. Hybrid CUDA expands the weights on the
GPU and computes the projections in FP32. CPU fallback expands 256 output
rows at a time. Compact weights stay mapped even with `--no-mmap`.
Quantization can change the image. Regenerate saved prompt embeddings when
switching encoder precision. [Encoder measurements](docs/encoder-and-vae.md#int8-qwen3-weights)

#### Optional INT8 double-block attention weights

For a **6.87 GiB** Klein 4B model, use the INT8 encoder above and replace
the transformer packing command with this one. Start from the original
BF16 transformer in a fresh destination directory.

```bash
./iris-quantize --compact-attention "$model/transformer/diffusion_pytorch_model.safetensors" \
  "$source_model"/transformer/diffusion_pytorch_model*.safetensors
```

This packs another 40 matrices across the image and text streams. Iris
Lite detects their precision at load time. Hybrid CUDA expands these
weights on the GPU and uses FP32 activations and matrix multiplication.
The [attention measurements](docs/quantization.md#int8-double-block-attention-weights)
cover the size reduction and changes in output. Peak RAM depends on
image dimensions, workspace size and how many mapped pages stay resident.

#### Experimental INT8 sidecars

The hybrid build supports opt-in INT8 weights for FLUX.2 single-block projections. INT8 can improve speed and change image details. Keep the original BF16 checkpoint for the rest of the model and for fallback, and leave the memory-mapped loader enabled.

With the INT8 sidecar selected, CUDA keeps eligible single-block intermediates on the GPU through attention, SwiGLU, and the output projection. If the resident block is unavailable, Iris Lite uses separate projections with GPU SwiGLU where possible. An expanded sidecar made with `--double-mlp` also enables GPU-resident double blocks when the workspace fits. GPU rounding can change same-seed image details.

On compute capability 6.1, the hybrid build transposes eligible FLUX.2
Klein 4B INT8 input and output weights on CUDA as it streams them in
single blocks. This uses the existing sidecar and workspace for both
resident and separate projections.

```bash
make iris-quantize
model=./flux-klein-4b
sidecar="$model/transformer/iris-single-int8.safetensors"
./iris-quantize "$sidecar" "$model"/transformer/diffusion_pytorch_model*.safetensors
IRIS_CUDA_INT8_WEIGHTS="$sidecar" ./iris -d "$model" -p "A red apple on a wooden table" -W 256 -H 256 --seed 42 -o output.png
```

Pass `--double-mlp` to the packer and choose a new output file to also quantize the large image and text MLP projections in the double blocks. On FLUX.2 Klein 4B, the expanded sidecar takes about 3.11 GiB of disk space, versus 2.29 GiB for single blocks. The sidecar is tied to the local source files. Regenerate it if the checkpoint is copied or replaced.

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

Run the test suite to verify your build produces correct output:

```bash
make test        # Compare with original-decoder references
make test-quick  # Run only the quick 64x64 test
make test-taef2 MODEL_DIR=flux-klein-4b  # CPU decoder test with TAEF2 installed
```

The reference PNG tests select `--decoder original` and check mean absolute
pixel difference against the existing tolerance. `make test-taef2` checks
decoder selection and decodes a known rectangular latent without running
the transformer.

**Test cases:**
| Test | Size | Steps | Purpose |
|------|------|-------|---------|
| Quick | 64x64 | 2 | Fast txt2img sanity check |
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

Download model weights from HuggingFace using one of these methods:

**4B Distilled model** (~16GB, fast 4-step inference):
```bash
./download_model.sh 4b                   # using curl
# or: python download_model.py 4b        # using huggingface_hub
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
| 4B distilled | `./flux-klein-4b` | ~16GB | VAE (~300MB), Transformer (~4GB), Qwen3-4B (~8GB) |
| 4B base | `./flux-klein-4b-base` | ~16GB | VAE (~300MB), Transformer (~4GB), Qwen3-4B (~8GB) |
| 9B distilled | `./flux-klein-9b` | ~30GB | VAE (~300MB), Transformer (~17GB), Qwen3-8B (~15GB) |
| 9B base | `./flux-klein-9b-base` | ~30GB | VAE (~300MB), Transformer (~17GB), Qwen3-8B (~15GB) |
| Z-Image-Turbo | `./zimage-turbo` | ~12GB | VAE, Transformer (~6B), Qwen3-4B |
| FLUX.3 distilled | `./flux-3-klein` | ~20GB | VAE (~300MB), Transformer (~11GB), Qwen3-VL-4B (~9GB) |
| FLUX.3 base | `./flux-3-klein-base` | ~20GB | VAE (~300MB), Transformer (~11GB), Qwen3-VL-4B (~9GB) |

## How Fast Is It?

- **Hybrid offload on a 2 GiB laptop GPU.** Four-step 512×512 FLUX.2 Klein 4B runs with within-block single-block GPU activation residency took about 120–126 seconds wall time across two measured prompts (and ~57–65 s with expanded INT8, double-block residency, and across-block single-block chaining). [Laptop baseline](docs/mx330-baseline-and-setup.md) · [Block residency & chaining](docs/block-residency-and-chaining.md)
- **Device CUDA on an 8 GiB GPU.** A four-step 1024×1024 FLUX.2 Klein 4B run completed in 10.7 seconds reported total time with 6.48 GiB peak sampled VRAM. The same integration study also measured Z-Image Turbo BF16 and a 16 GiB configuration. [CUDA integration benchmarks](docs/historical-comparisons.md#device-cuda-integration-on-8-gib-and-16-gib-gpus-2026-11-29)

These measurements use different systems and workloads. See the [chronological benchmark index](BENCHMARKS.md) for the full series, and the [low-memory roadmap and system map](LOW_MEMORY_ROADMAP.md) for current coverage and priorities.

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

**Maximum resolution**: 1792x1792 pixels. The model produces good results up to this size; beyond this resolution image quality degrades significantly (this is a model limitation, not an implementation issue).

**Minimum resolution**: 64x64 pixels.

Dimensions should be multiples of 16 (the VAE downsampling factor).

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
| VAE | AutoencoderKL, 128 latent channels, 8x spatial compression | Same |

Architecture dimensions are read automatically from the model's config JSON files at load time.

The distilled and base variants differ in inference:

| | Distilled | Base |
|---|-----------|------|
| Steps | 4 | 50 (default) |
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

Each model family has its own default schedule. Alternative schedules (`--linear`, `--power`, `--sigmoid`, `--flowmatch`) are available for experimentation. Any schedule can be used with any model.

### Flux Distilled (4B / 9B)

The distilled models use a **shifted sigmoid** schedule (matching the official BFL distillation). This schedule concentrates most steps in the high-noise regime and is part of the distillation training -- changing it will produce poor results. Use 4 steps (the default).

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

### 4B model

With mmap (default):

| Phase | Memory |
|-------|--------|
| Text encoding | ~2GB (layers loaded on-demand) |
| Diffusion | ~1-2GB (blocks loaded on-demand) |
| Peak | ~4-5GB |

With `--no-mmap` (all weights in RAM):

| Phase | Memory |
|-------|--------|
| Text encoding | ~8GB (encoder weights) |
| Diffusion | ~8GB (transformer ~4GB + VAE ~300MB + activations) |
| Peak | ~16GB (if encoder not released) |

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

Memory-mapped weight loading is enabled by default. Use `--no-mmap` to disable and load all weights upfront.

```bash
./iris -d flux-klein-4b -p "A cat" -o cat.png           # mmap (default)
./iris -d flux-klein-4b -p "A cat" -o cat.png --no-mmap # load all upfront
```

**How it works:** Instead of loading all model weights into RAM upfront, mmap keeps the safetensors files memory-mapped and loads weights on-demand:

- **Text encoder (Qwen3):** Each of the 36 transformer layers (~400MB each) is loaded, processed, and immediately freed. Only ~2GB stays resident instead of ~8GB.
- **Denoising transformer:** Each of the 5 double-blocks (~300MB) and 20 single-blocks (~150MB) is loaded on-demand and freed after use. Only ~200MB of shared weights stays resident instead of ~4GB.

For FLUX.2 Klein 4B, the mmap path can reduce host memory from roughly 16 GB to 4–5 GB. Actual memory use varies by configuration.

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
typedef struct {
    int width;              /* Output width in pixels (default: 256) */
    int height;             /* Output height in pixels (default: 256) */
    int num_steps;          /* Denoising steps, 0 = auto (4 distilled, 50 base, 9 zimage) */
    int64_t seed;           /* Random seed, -1 for random (default: -1) */
    float guidance;         /* CFG guidance scale, 0 = auto (1.0 distilled, 4.0 base, 0.0 zimage) */
    int linear_schedule;    /* Use linear timestep schedule (0 = shifted sigmoid) */
    int power_schedule;     /* Use power curve timestep schedule */
    float power_alpha;      /* Exponent for power schedule (default: 2.0) */
} iris_params;

/* Initialize with sensible defaults (auto steps and guidance from model type) */
#define IRIS_PARAMS_DEFAULT { 256, 256, 0, -1, 0.0f, 0, 0, 2.0f }
```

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

MIT
