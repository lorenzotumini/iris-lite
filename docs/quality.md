# Iris Lite Quality v1

This is the standalone 6.87 GiB conversion of the **distilled FLUX.2 Klein
4B** model for Iris Lite. The [model card](../models/quality/README.md)
describes the format, measurements and limitations.

To add the one-step text-to-image model, [install Fast alongside Quality](fast.md#install-alongside-quality).
Sharing the encoder, tokenizer and VAE saves 3.08 GiB.

## Use a prebuilt model

Quality v1 retains the original VAE. [Installing TAEF2](../README.md#flux2-decoder-selection)
in the shared cache enables automatic fast decoding without modifying
the release directory. Use `--decoder original` for the release reference images.

Copy the published model ID from Hugging Face into `MODEL_ID`. Run from
the directory containing the [Iris Lite executable](../README.md#quick-start).

```bash
MODEL_ID=owner/iris-lite-quality
hf download "$MODEL_ID" --local-dir iris-lite-quality
(cd iris-lite-quality && sha256sum -c SHA256SUMS)
./iris -d iris-lite-quality -p "A red apple on a wooden table" \
  -W 512 -H 512 --steps 4 --seed 123 -o apple.png
```

The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
is only needed for Hub transfers. Once downloaded, this directory works offline.

## Build from the original weights

Use the original `./download_model.sh 4b` directory if you already have it.
The packer checks [16 input hashes](../models/quality/source.sha256) before
conversion. If a file differs, download the pinned version into a fresh
directory. This command skips the redundant single-file transformer at
the root of the upstream repository.

```bash
hf download black-forest-labs/FLUX.2-klein-4B \
  --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 \
  --include model_index.json --include 'text_encoder/*' --include 'tokenizer/*' \
  --include 'transformer/*' --include 'vae/*' \
  --local-dir flux-klein-4b
```

On Linux or WSL, allow about 10 GiB of free space in addition to the
original weights. Use a new destination on a local filesystem.

```bash
make iris-quantize
python3 pack_flux2_quality.py ./flux-klein-4b ./iris-lite-quality
(cd iris-lite-quality && sha256sum -c SHA256SUMS)
```

The script uses Python's standard library and the existing C quantizer.
It packs the first 27 Qwen3 layers with `--int8` and runs
`iris-quantize --compact-attention` on the transformer. The encoder's
temporary BF16 file is released before transformer conversion. Only the
required assets, model card, upstream license and checksums go into the
new directory. The script does not publish anything.

The v1 reference build has these SHA-256 digests. The generated
`SHA256SUMS` covers the configuration, tokenizer, model card and license too.

```text
f925d213d7c7f4022cb36967e31f3ae8c22385a3988a4d6e25cd504b39bce9dd  text_encoder/model.safetensors
fb3e021e51b8dd6ef3952c5870d4844f889480f2ffb7062b3fdabb7b59a5efdf  transformer/diffusion_pytorch_model.safetensors
ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04  vae/diffusion_pytorch_model.safetensors
```

## Release checklist for maintainers

1. Compare the three standard FLUX.2 test images against the validated
   Quality outputs. Check a new prompt at the same seed against the original
   model. Review the [quantization results](quantization.md) and record
   any limitations. Ensure the source recipe is available at the link in
   the model card.
2. Create a **private** model repository on the
   [Hub](https://huggingface.co/new) named `iris-lite-quality`. Select the
   Apache 2.0 license. Use a [fine-grained token](https://huggingface.co/settings/tokens)
   with write permission for that repository. Enter it at the interactive
   login prompt. Keep tokens out of files and command arguments.
3. Check the account and repository visibility. Upload only the standalone
   model folder, with its `README.md` at the repository root.

```bash
MODEL_ID=owner/iris-lite-quality
hf auth login
hf auth whoami
hf upload "$MODEL_ID" ./iris-lite-quality . --commit-message "Iris Lite Quality v1"
```

4. Download the private copy into a new directory, verify `SHA256SUMS`
   and generate the apple example with the downloaded files. Review the
   rendered card and file list. Change visibility in
   [repository settings](https://huggingface.co/docs/hub/repositories-settings)
   when ready. Replace the example model ID in the quick start with the
   public ID and record the Hub commit for reproducible downloads.
