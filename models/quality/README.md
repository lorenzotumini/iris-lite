---
license: apache-2.0
base_model: black-forest-labs/FLUX.2-klein-4B
base_model_relation: quantized
pipeline_tag: text-to-image
tags:
  - iris-lite
  - flux
  - image-to-image
  - int8
  - safetensors
---

# Iris Lite Quality

Generate and edit images locally with [Iris Lite](https://github.com/lorenzotumini/iris-lite).
This community conversion of Black Forest Labs' distilled FLUX.2 Klein 4B
includes the transformer, Qwen3 text encoder, tokenizer and VAE in **6.87 GiB**.
All weights needed for inference are included. Use Iris Lite's compact
Safetensors loader. Standard Diffusers and GGUF loaders do not understand
the packed projections.

## Generate an image

Use Linux or WSL with Git, Make, a C compiler, OpenBLAS development
files, curl and sha256sum. The download script verifies the files.
For NVIDIA GPUs with a compatible CUDA toolkit, replace `make blas` with
[`make cuda`](https://github.com/lorenzotumini/iris-lite#cuda-execution-modes).
Iris Lite selects the execution mode automatically. To force hybrid
offload, add `--cuda-mode hybrid` to the `./iris` command.

```bash
git clone https://github.com/lorenzotumini/iris-lite.git
cd iris-lite
make blas
./download_model.sh quality
./iris -d iris-lite-quality -p "A red apple on a wooden table" \
  -W 512 -H 512 --steps 4 --seed 123 -o apple.png
```

For editing, add `-i input.png` and describe the desired change in the prompt.
Keep memory mapping enabled. Four steps are recommended for finished images.
Use `--steps 2` to preview a composition. For one-step drafts with a
different transformer, try [Iris Lite Fast](https://huggingface.co/lorenzotumini/iris-lite-fast).

The original VAE is included. Iris Lite's download scripts also install
[TAEF2](https://github.com/lorenzotumini/iris-lite#flux2-decoder-selection)
for faster reference encoding and decoding. Use `--encoder original` for
the original reference encoder or `--decoder original` for both original paths.

Recent Iris Lite builds automatically select 128, 256 or 512 text positions
to fit the prompt and chat template. If a detail looks wrong, try the same
seed with `--text-context 512` for the original rendering. This can change
composition and takes longer for short prompts. Use the same setting when
exporting prompt embeddings.

## What changed

The source is [FLUX.2 Klein 4B, revision e7b7dc2](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294).
Iris Lite repacked the first 27 Qwen3 layers used by the image model and
updated the encoder configuration. The token table, 189 encoder projections
and 100 transformer projections use symmetric INT8 weights with one FP32
scale per row. The remaining retained weights keep their source precision.
The tokenizer and VAE are unchanged. The hybrid CUDA path uses FP32
activations for Qwen3. Transformer projections can use INT8 arithmetic.

## Measurements and limitations

On a GeForce MX330 laptop under WSL, the four-step 512×512 apple test
peaked at **4.50 GiB process RSS** with a fresh prompt. This figure excludes
the operating system and other applications. Speed and memory depend on
the backend, resolution, prompt and available file cache.

Quantization can change composition and fine details even with the same
seed. Regenerate cached embeddings when switching encoders. Check text,
faces and object geometry before using an image. See the [original model
card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) for intended
uses and limitations.

## License and reproduction

Distributed under the [Apache License 2.0](LICENSE.md). Black Forest Labs
created the original model. This is an independent conversion for Iris Lite.
The [Quality recipe](https://github.com/lorenzotumini/iris-lite/blob/main/docs/models.md)
describes the source checksums and local build.
