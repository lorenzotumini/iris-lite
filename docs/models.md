# Iris Lite model recipes and releases

Iris Lite ships two compact INT8 **FLUX.2 Klein 4B** models: **Quality v1**
(4-step general generation, editing, and multi-reference) and **Fast v1**
(1-step text-to-image using EPFL VITA's RDM transformer). Both share the
same INT8 Qwen3 encoder, tokenizer, and original VAE.

For downloading and running prebuilt models, see the main
[README](../README.md#quick-start). The self-contained model cards bundled
into the Hugging Face downloads live in
[models/quality/README.md](../models/quality/README.md) and
[models/fast/README.md](../models/fast/README.md).

## Iris Lite Quality v1

Quality v1 converts the distilled FLUX.2 Klein 4B checkpoint into a
standalone **6.87 GiB** directory. It keeps the original VAE and tokenizer;
installing TAEF2 in the shared cache enables faster decoding without
modifying the model directory (use `--decoder original` for the release
reference images).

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

Reference SHA-256 digests for v1 (`SHA256SUMS` also covers config,
tokenizer, model card, and license):

```text
f925d213d7c7f4022cb36967e31f3ae8c22385a3988a4d6e25cd504b39bce9dd  text_encoder/model.safetensors
fb3e021e51b8dd6ef3952c5870d4844f889480f2ffb7062b3fdabb7b59a5efdf  transformer/diffusion_pytorch_model.safetensors
ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04  vae/diffusion_pytorch_model.safetensors
```

## Iris Lite Fast v1

Fast v1 pairs [EPFL VITA's RDM transformer](https://huggingface.co/epfl-vita/flux2-klein-1step-rdm)
with the Quality v1 INT8 recipe. See the
[MX330 evaluation](mx330-baseline-and-setup.md#rdm-prompt-and-resolution-checks)
for prompt and resolution checks.

Key behavioral differences from Quality:
- **Defaults:** Both CLI and interactive mode default to 512×512 and 1 step. Keep `transformer/config.json` with the weights—its `iris_lite_variant` value (`flux2-klein-4b-rdm-v1`) selects Fast even if the directory is renamed.
- **Prompt length:** Fast takes **48 Qwen3 positions** including 12 chat-template tokens. Iris warns and truncates if a prompt exceeds 48 positions.
- **Text-to-image only & different compositions:** RDM is a separately trained transformer, so the same seed can produce different compositions from Quality. For edits or a preview of a Quality image, use Quality (`--steps 2`).
- **Saved embeddings:** Keep embedding files separate. Fast uses `48 × 7680` FP32 values (1.41 MiB); Quality uses `512 × 7680` (15 MiB). Raw `.f32` files do not carry encoder identifiers.
- **Library API:** Callers can query `iris_is_rdm(ctx)`, `iris_default_steps(ctx)`, and `iris_text_rows(ctx)`. Set `params.width` and `params.height` explicitly to 512 for the tested resolution (`IRIS_PARAMS_DEFAULT` still uses 256).

### Install alongside Quality

If you already have a Quality v1 directory, you can save **3.08 GiB** by
hard-linking its Qwen3 encoder, tokenizer, and VAE into Fast (total
**10.66 GiB** instead of 13.74 GiB). The packer verifies the shared assets
against pinned hashes and never needs the Quality transformer.

By default the packer hard-links shared files on the same filesystem.
**Treat shared files as read-only**—editing a linked file in place affects
both models. Either directory can be moved or removed independently.
Copying, archiving, or uploading directories separately can duplicate the
shared bytes. Use `--copy` for independent files or across filesystems.

**From a prepacked Fast v1 transformer** (downloads 3.79 GiB, no quantizer or BF16 weights needed; allow ~7.6 GiB free during install):

```bash
python3 - <<'PY'
import subprocess
import tempfile
from pathlib import Path

filename = "transformer/diffusion_pytorch_model.safetensors"
with tempfile.TemporaryDirectory(dir=".") as tmp:
    subprocess.run(["hf", "download", "lorenzotumini/iris-lite-fast", filename,
                    "--local-dir", tmp], check=True)
    subprocess.run(["python3", "pack_flux2_fast.py", "iris-lite-quality",
                    Path(tmp) / filename, "iris-lite-fast"], check=True)
PY
(cd iris-lite-fast && sha256sum -c SHA256SUMS)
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
| Reference Fast v1 transformer | `704b7f2d32347612c24de7aec0b04961a7a302671c8a2864970094033d8b5056` |

### Verification

```bash
(cd iris-lite-fast && sha256sum -c SHA256SUMS)
du -sh iris-lite-quality iris-lite-fast
python3 debug/test_fast.py ./iris-lite-fast ./iris-lite-quality --shared
```

`debug/test_fast.py` checks defaults, prompt truncation, saved embedding
dimensions, and a generation. Omit `--shared` for a standalone copy. `du`
counts hard-linked files once, in the first directory listed.

## Releases and maintainer checklist

The recipes, model cards, and checksums above describe specific v1
weights. Keep a record of the engine commit and Hugging Face revision used
for each verification.

| Model | Engine | Hugging Face revision | SHA-256 of `SHA256SUMS` |
| --- | --- | --- | --- |
| Quality v1 | `90c742d` | [f784a15](https://huggingface.co/lorenzotumini/iris-lite-quality/tree/f784a15bf6006d1d563d2c7fe2fab290c6ff249a) | `be5c53fd65ca20990df7ff80e2bf33c20d370da24a5edaac286669cf4ad8c71c` |
| Fast v1 | `90c742d` | [8437f75](https://huggingface.co/lorenzotumini/iris-lite-fast/tree/8437f7591f60ba65c4a6b6b5cd009446b96df398) | `1d6c91f73e04a9db483e8b7362977d1474a96e1ca6d5999d8fc06b3ba5a19a9d` |

### Prepare a release

1. Build from pinned inputs in a clean directory. Confirm all
   `SHA256SUMS` entries, the model card, source attribution, license, and
   variant configuration.
2. Run `make test` with the original Klein weights and compare Quality
   against the [reference results](quantization.md#iris-lite-quality-v1).
   For the pair, run `python3 debug/test_fast.py ./iris-lite-fast ./iris-lite-quality --shared`
   (omit `--shared` for independent copies). Check a fresh prompt, a saved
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
hf upload "$repo" "$model" . --commit-message "Release $model v1"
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
