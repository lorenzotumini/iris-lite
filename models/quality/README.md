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

# Iris Lite Quality v1

Generate and edit images locally with [Iris Lite](https://github.com/lorenzotumini/iris-lite).
This community conversion of Black Forest Labs' distilled FLUX.2 Klein 4B
includes the transformer, Qwen3 text encoder, tokenizer and VAE in **6.87 GiB**.
All weights needed for inference are included. Use Iris Lite's compact
Safetensors loader. Standard Diffusers and GGUF loaders do not understand
the packed projections.

## Generate an image

Build [Iris Lite](https://github.com/lorenzotumini/iris-lite#quick-start)
with `make cuda-offload` for hybrid NVIDIA inference on Linux or WSL, or
`make blas` for CPU inference. Copy the full model ID from this page
into `MODEL_ID`. Run these commands from the Iris Lite directory.

```bash
MODEL_ID=owner/iris-lite-quality
hf download "$MODEL_ID" --local-dir iris-lite-quality
(cd iris-lite-quality && sha256sum -c SHA256SUMS)
./iris -d iris-lite-quality -p "A red apple on a wooden table" \
  -W 512 -H 512 --steps 4 --seed 123 -o apple.png
```

For editing, add `-i input.png` and describe the desired change in the prompt.
Keep memory mapping enabled. Four steps are recommended for finished images.
Two steps can give a rough preview.

## What changed

The source is [FLUX.2 Klein 4B, revision e7b7dc2](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294).
Iris Lite repacked the first 27 Qwen3 layers used by the image model and
updated the encoder configuration. The token table, 189 encoder projections
and 100 transformer projections use symmetric INT8 weights with one FP32
scale per row. The remaining retained weights keep their source precision.
The tokenizer and VAE are unchanged. The hybrid CUDA path uses FP32
activations and matrix multiplication.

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
The [Quality recipe](https://github.com/lorenzotumini/iris-lite/blob/main/docs/quality.md)
describes the source checksums and local build.
