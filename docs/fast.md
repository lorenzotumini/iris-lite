# Iris Lite Fast v1

Fast is a one-step FLUX.2 Klein 4B text-to-image model. It uses
[EPFL VITA's RDM transformer](https://huggingface.co/epfl-vita/flux2-klein-1step-rdm)
with the [Quality v1](quality.md) INT8 recipe. See the [model card](../models/fast/README.md)
and [MX330 comparisons](mx330-baseline-and-setup.md#rdm-prompt-and-resolution-checks).

## Run Fast

**The Fast Hub upload is pending.** For now, [install Quality](quality.md#use-a-prebuilt-model)
and [build Fast from the original RDM transformer](#from-the-original-rdm-transformer).
Then run the `./iris` command below.

After [building Iris Lite](../README.md#quick-start), use the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
to download the [complete Fast model](https://huggingface.co/lorenzotumini/iris-lite-fast).
If you already have Quality, skip the full download and follow
[Install alongside Quality](#install-alongside-quality) instead.

```bash
hf download lorenzotumini/iris-lite-fast --local-dir iris-lite-fast
(cd iris-lite-fast && sha256sum -c SHA256SUMS)
./iris -d ./iris-lite-fast -p "Watercolor of a yellow tram crossing a snowy square at dusk" \
  --seed 294 -o tram.png
```

The CLI and interactive mode default to 512×512 and one step for Fast.
Keep the transformer and its `transformer/config.json` together. The
`iris_lite_variant` value `flux2-klein-4b-rdm-v1` selects Fast even if the
model directory is renamed. Ordinary distilled Klein keeps its four-step
default. Use Quality for edits or for a two-step preview of a four-step
Quality image. A Fast image can have a different composition at the same seed.

Keep prompts short. Fast takes 48 Qwen3 positions including 12 chat
template tokens. Iris warns if the input exceeds this length, then uses
the first 48 positions. Each model needs its own saved embeddings.
Fast uses 48 × 7680 FP32 values (1.41 MiB), Quality uses 512 × 7680
(15 MiB). Files are raw floats and do not carry encoder identifiers.

```bash
./iris -d ./iris-lite-fast -p "A black cat sitting on a stack of books" --save-embeddings cat-fast.f32
./iris -d ./iris-lite-fast -e cat-fast.f32 --seed 608 -o cat.png
```

[Install TAEF2 once](../README.md#flux2-decoder-selection) for both models.
The original decoder remains available with `--decoder original`.
Library callers can query `iris_is_rdm(ctx)`, `iris_default_steps(ctx)` and
`iris_text_rows(ctx)`. Set width and height explicitly to 512 for the
tested resolution. The common C parameter initializer still uses 256.

## Install alongside Quality

Start with a [Quality v1 directory](quality.md). The packer verifies
the required assets against pinned hashes. It never needs the Quality
transformer itself. Choose one of the following sources and a new
destination directory. Run from the Iris Lite checkout.

### From a prepacked Fast v1 transformer

Download only the Fast transformer (3.79 GiB). The packer recognizes
the reference file by SHA-256 and skips conversion. No quantizer or
BF16 weights are required. The following commands run from the project
root and use a temporary directory for the download. Allow 7.6 GiB
of free space during installation. After the temporary copy is released,
Fast adds 3.79 GiB to the Quality installation.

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

### From the original RDM transformer

Use an existing BF16 RDM file or download just the pinned transformer.
Building from BF16 requires about 11.1 GiB of working space beyond the
source files for a temporary layout conversion and the INT8 output.

```bash
hf download epfl-vita/flux2-klein-1step-rdm model.safetensors \
  --revision 1958ff2cfa9fc3bbab930a121dd0eb920bf6cc12 --local-dir flux2-klein-1step-rdm
make iris-quantize
python3 pack_flux2_fast.py ./iris-lite-quality ./flux2-klein-1step-rdm/model.safetensors ./iris-lite-fast
```

The packer splits double-block QKV, swaps the two halves of the final
modulation and runs `iris-quantize --compact-attention`. The conversion
uses the Python standard library. The source and Quality files remain
unchanged.

| File | SHA-256 |
|---|---|
| Pinned RDM BF16 | `bc2d793ef21301c9f8a46e1c78bdb39a5d203e9604e664c1507652c4c3ffe8a1` |
| Reference Fast v1 transformer | `704b7f2d32347612c24de7aec0b04961a7a302671c8a2864970094033d8b5056` |

## Sharing and verification

By default the packer hard-links the encoder, tokenizer and VAE files
on the same filesystem. Each model is 6.87 GiB on its own. Together
they occupy **10.66 GiB**, saving **3.08 GiB**. Each directory has
its own transformer, configuration, model card, license and checksums.
Either directory can be moved or removed independently. **Treat shared
files as read-only.** Editing a linked file in place affects both
models. Build updates into a fresh directory. Copying, archiving or
uploading directories separately can duplicate the shared bytes.

Use `--copy` for separate files or for an installation across filesystems.
A complete Fast directory works offline without Quality. The packer
does not upload files.

```bash
(cd iris-lite-fast && sha256sum -c SHA256SUMS)
du -sh iris-lite-quality iris-lite-fast
python3 debug/test_fast.py ./iris-lite-fast ./iris-lite-quality --shared
```

The test checks defaults, truncation, saved embedding dimensions and a
generation. Omit `--shared` for a standalone copy. The `du` command
counts linked files once, in the first directory listed.
