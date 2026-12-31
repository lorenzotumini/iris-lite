# Iris Lite model recipes and releases

Iris Lite ships two compact INT8 **FLUX.2 Klein 4B** models: **Quality**
(4-step general generation, editing, and multi-reference) and **Fast**
(1-step text-to-image using EPFL VITA's RDM transformer). Both share the
same INT8 Qwen3 encoder, tokenizer, and original VAE.

For downloading and running prebuilt models, see the main
[README](../README.md#quick-start). The self-contained model cards bundled
into the Hugging Face downloads live in
[models/quality/README.md](../models/quality/README.md) and
[models/fast/README.md](../models/fast/README.md).

## Iris Lite Quality

Quality converts the distilled FLUX.2 Klein 4B checkpoint into a
standalone **6.87 GiB** directory. It keeps the original VAE and tokenizer.
Both Iris Lite downloaders install TAEF2 separately in the shared cache
for faster reference encoding and decoding. Use `--decoder original --text-context 512`
for the original Quality release reference images.

Quality uses the smallest of 128, 256 and 512 rows that fits the prompt
including the chat template. This applies to generation, editing and
embedding export. Iris warns if the total exceeds 512. The 4B distilled
loader checks the compact INT8 markers in both the encoder and transformer.
Fast has its own variant flag and keeps its fixed 48 rows.

For adaptive Quality, `iris_text_rows(ctx)` returns zero. Use the actual
row count from `iris_encode_text`. To reproduce the original behavior,
call `iris_set_text_context(ctx, 512)` before encoding. Pass zero to
restore the model default.

### Build from the original weights

You can reuse an existing `./download_model.sh 4b` directory. The packer
verifies [16 input hashes](../models/quality/source.sha256) before
converting. If a file differs, download the pinned revision into a fresh
directory (this skips the redundant single-file transformer at the root
of the upstream repository):

```bash
hf download black-forest-labs/FLUX.2-klein-4B \
  --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 \
  --include model_index.json --include 'text_encoder/*' --include 'tokenizer/*' \
  --include 'transformer/*' --include 'vae/*' \
  --local-dir flux-klein-4b
```

On Linux or WSL, allow about 10 GiB of free space beyond the original
weights and use a new destination directory on a local filesystem:

```bash
make iris-quantize
python3 pack_flux2_quality.py ./flux-klein-4b ./iris-lite-quality
(cd iris-lite-quality && sha256sum -c SHA256SUMS)
```

The script uses Python's standard library and `iris-quantize`. It packs
the first 27 Qwen3 layers with `--int8` (releasing the temporary BF16
encoder before transformer conversion) and runs
`iris-quantize --compact-attention` on the transformer. Only the required
weights, model card, Apache 2.0 license, and checksums are written. The
script does not upload anything.

Reference SHA-256 digests (`SHA256SUMS` also covers config,
tokenizer, model card, and license):

```text
f925d213d7c7f4022cb36967e31f3ae8c22385a3988a4d6e25cd504b39bce9dd  text_encoder/model.safetensors
fb3e021e51b8dd6ef3952c5870d4844f889480f2ffb7062b3fdabb7b59a5efdf  transformer/diffusion_pytorch_model.safetensors
ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04  vae/diffusion_pytorch_model.safetensors
```

## Iris Lite Fast

Fast pairs [EPFL VITA's RDM transformer](https://huggingface.co/epfl-vita/flux2-klein-1step-rdm)
with the Quality INT8 recipe. EPFL VITA [trained and evaluated this
one-step checkpoint at 512×512](https://huggingface.co/epfl-vita/flux2-klein-1step-rdm#caveats).
Iris accepts larger sizes. Start at 512×512 for drafts and check for
distorted or duplicated features at [higher resolutions](mx330-baseline-and-setup.md#fast-outside-its-training-resolution).
See the [MX330 evaluation](mx330-baseline-and-setup.md#rdm-prompt-and-resolution-checks)
for more examples.

Key behavioral differences from Quality:
- **Defaults:** Both CLI and interactive mode default to 512×512 and 1 step. Keep `transformer/config.json` with the weights—its `iris_lite_variant` value (`flux2-klein-4b-rdm-v1`) selects Fast even if the directory is renamed.
- **Prompt length:** Fast takes **48 Qwen3 positions** including 12 chat-template tokens. Iris warns and truncates if a prompt exceeds 48 positions.
- **Text-to-image only & different compositions:** RDM is a separately trained transformer, so the same seed can produce different compositions from Quality. For edits or a preview of a Quality image, use Quality (`--steps 2`).
- **Saved embeddings:** Keep embedding files separate. Fast uses 48 rows (1.41 MiB) and Quality uses 128, 256 or 512 (3.75, 7.5 or 15 MiB). Each row contains 7,680 FP32 values. Raw `.f32` files do not carry encoder identifiers.
- **Library API:** Callers can query `iris_is_rdm(ctx)`, `iris_default_steps(ctx)`, and `iris_text_rows(ctx)`. Set `params.width` and `params.height` explicitly to 512 for the tested resolution (`IRIS_PARAMS_DEFAULT` still uses 256).

### Install alongside Quality

For a new install or to add the missing model to an existing installation, run
one of these commands from the project directory.

```bash
./download_model.sh lite
# or: python3 download_model.py lite
```

The installer creates `iris-lite-quality` and `iris-lite-fast` in the current
directory. Use `lite --output-dir ~/models` with either downloader to put both
folders under `~/models`. The [TAEF2 checkpoint](../README.md#flux2-decoder-selection)
goes in the shared cache even with a custom model directory.

The pair takes **10.66 GiB** plus 10.7 MB for TAEF2. The installer verifies
both manifests and hard-links matching encoder, tokenizer and VAE files,
including when you already have Fast. Adding Fast to Quality downloads
only the 3.79 GiB transformer and small metadata files. On filesystems
without hard links, the installer warns and copies the shared files
instead. Allow **13.74 GiB** for separate copies.

**Treat hard-linked files as read-only.** Editing one in place affects both
models. Either model directory can be removed independently. Rerunning the
installer verifies completed files and replaces changed files individually.

#### Build Fast locally

If you already have a prepacked Fast transformer, you can build Fast offline.
The packer verifies the shared components against pinned hashes. Use a new
destination and add `--copy` for independent files or across filesystems.

```bash
python3 pack_flux2_fast.py ./iris-lite-quality /path/to/transformer/diffusion_pytorch_model.safetensors ./iris-lite-fast
```

**From the original BF16 RDM transformer** (requires ~11.1 GiB working space beyond source files for temporary layout conversion and INT8 output):

```bash
hf download epfl-vita/flux2-klein-1step-rdm model.safetensors \
  --revision 1958ff2cfa9fc3bbab930a121dd0eb920bf6cc12 --local-dir flux2-klein-1step-rdm
make iris-quantize
python3 pack_flux2_fast.py ./iris-lite-quality ./flux2-klein-1step-rdm/model.safetensors ./iris-lite-fast
```

The packer splits double-block QKV, swaps the two halves of the final
modulation, and runs `iris-quantize --compact-attention`. Source and
Quality files remain unchanged.

| File | SHA-256 |
| --- | --- |
| Pinned RDM BF16 | `bc2d793ef21301c9f8a46e1c78bdb39a5d203e9604e664c1507652c4c3ffe8a1` |
| Reference Fast transformer | `704b7f2d32347612c24de7aec0b04961a7a302671c8a2864970094033d8b5056` |

### Verification

```bash
(cd iris-lite-fast && sha256sum -c SHA256SUMS)
du -sh iris-lite-quality iris-lite-fast
make test-compact SHARED=1
```

The compact test checks defaults, prompt truncation, adaptive lengths,
the 512-row override and generation with each transformer. Fast runs at its default
512×512 and Quality uses 64×64 to keep the check short. Omit `SHARED=1`
for independent copies. `du` counts linked files once, in the first directory.
For a custom location, use
`make test-compact FAST_DIR=~/models/iris-lite-fast QUALITY_DIR=~/models/iris-lite-quality`.

## Optional x2plus upscaler

Install with `./download_model.sh x2plus` or `python3 download_model.py x2plus`.
Both use the same Python standard-library extractor. It verifies the
[official RealESRGAN_x2plus checkpoint](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth)
before reading its ZIP entries. It inspects the archive metadata without
executing pickle. The packed file contains 351 FP32 weight and bias pairs
in execution order. A second SHA-256 check precedes atomic installation.
Rerunning the command verifies an existing file and repairs it if necessary.

The [upscaler](../README.md#upscaling) is shared across all model families.
Keep its weights separate from the Quality and Fast releases. Fast
upscaling uses the built-in Lanczos filter and requires no weights.

## Releases and maintainer checklist

The recipes, model cards, and checksums above identify the exact
weights. Keep a record of the engine commit and Hugging Face revision used
for each verification.

| Model | Engine | Hugging Face revision | SHA-256 of `SHA256SUMS` |
| --- | --- | --- | --- |
| Quality | `90c742d` | [a9eb4e9](https://huggingface.co/lorenzotumini/iris-lite-quality/tree/a9eb4e9bf1ffb22c522f83605263f44cbdbc62be) | `7fb836cb50b083c216eb1af006cfa31786ef128e36143be8b4e5f427c8e6e048` |
| Fast | `90c742d` | [6ead901](https://huggingface.co/lorenzotumini/iris-lite-fast/tree/6ead9013219dfa4f773e1bcef08e82c123d0b7ec) | `9c0951ec2e23ea8a722865b6a306eb019ec25aad96d159eb58b16b69f07a0517` |

On 2026-12-31 both model cards switched to the unified CUDA instructions
and documented the latest download defaults. Only `README.md` and its
entry in `SHA256SUMS` changed. We fetched both files again at each new
revision and compared them byte for byte with the prepared files.

| Model | Hugging Face revision | SHA-256 of `SHA256SUMS` |
|---|---|---|
| Quality | [42ab10f](https://huggingface.co/lorenzotumini/iris-lite-quality/tree/42ab10f1cf037228a907bccf3aba04365f65ed39) | `0bfb599dd8f3a05bb0b245531becaf09e54ac381fcee4e51e97676196c7b590c` |
| Fast | [2a81be2](https://huggingface.co/lorenzotumini/iris-lite-fast/tree/2a81be228a75cab0fb220f2e8d77613017367e6b) | `7533e01ed21354f68b524b21d578d575a525ae9519981ab2f30627798c45f5de` |

### Prepare a release

1. Build from pinned inputs in a clean directory. Confirm all
   `SHA256SUMS` entries, the model card, source attribution, license, and
   variant configuration.
2. Run `make test` with the original Klein weights and compare Quality
   against the [reference results](quantization.md#iris-lite-quality).
   For the pair, run `make test-compact SHARED=1`
   (omit `SHARED=1` for independent copies). Check a fresh prompt, a saved
   embedding, and a Quality edit.
3. Confirm only intended files are included (17 files listed in
   `SHA256SUMS` plus the manifest itself). Exclude caches, credentials,
   optional TAEF2 weights, source checkpoints, sidecars, and experiment
   outputs.

### Stage and verify

For a first release, create a private Hub repository and sign in with a
write-scoped token (`hf auth login`, check with `hf auth whoami`). From
the project root:

```bash
model=iris-lite-quality  # or iris-lite-fast
repo="lorenzotumini/$model"
(cd "$model" && sha256sum -c SHA256SUMS)
hf upload "$repo" "$model" . --commit-message "Release $model"
```

Record the resulting commit and verify remote file names, sizes, and
SHA-256 digests (including small files and the model card). Test a clean
download with `revision` set to that commit:

```bash
check=$(mktemp -d)
hf download "$repo" --revision "$revision" --local-dir "$check"
(cd "$check" && sha256sum -c SHA256SUMS)
./iris -d "$check" -p "A red apple on a wooden table" -W 512 -H 512 --seed 123 -o "$check/apple.png"
```

Review the rendered model card before making the repository public, then
confirm unauthenticated downloads work. For later versions, use a staging
repo or branch so the public release stays intact during review.
