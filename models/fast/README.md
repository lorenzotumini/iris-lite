---
license: apache-2.0
base_model: epfl-vita/flux2-klein-1step-rdm
base_model_relation: quantized
pipeline_tag: text-to-image
tags:
  - iris-lite
  - flux
  - int8
  - safetensors
---

# Iris Lite Fast v1

A one-step text-to-image model for [Iris Lite](https://github.com/lorenzotumini/iris-lite).
This community conversion uses [EPFL VITA's RDM transformer](https://huggingface.co/epfl-vita/flux2-klein-1step-rdm)
and the Qwen3 encoder, tokenizer and VAE from
[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B).
Iris Lite repacks the weights using the Quality v1 INT8 recipe. The
transformer uses split double-block attention projections and the Iris
modulation order. Use the Iris Lite loader with Fast support.

## Generate

Use Linux or WSL with Git, Make, a C compiler, OpenBLAS development
files and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).
For an older NVIDIA GPU with a compatible CUDA toolkit, replace `make blas`
with [`make cuda-offload`](https://github.com/lorenzotumini/iris-lite#cuda-hybrid-offload).

```bash
git clone https://github.com/lorenzotumini/iris-lite.git
cd iris-lite
make blas
hf download lorenzotumini/iris-lite-fast --local-dir iris-lite-fast
(cd iris-lite-fast && sha256sum -c SHA256SUMS)
./iris -d iris-lite-fast -p "Watercolor of a yellow tram crossing a snowy square at dusk" \
  -W 512 -H 512 --seed 294 -o tram.png
```

The 6.87 GiB model includes the original VAE. Iris Lite selects the optional
[TAEF2 decoder](https://github.com/lorenzotumini/iris-lite#flux2-decoder-selection)
automatically when installed. Keep the transformer config
with the weights so Iris selects one step and 48 text positions.

## Limits

Use short prompts. The 48 positions include 12 chat template tokens.
Late details can be truncated. Hands, lettering, object counts and geometry
can be unreliable. A seed can produce a different composition in Quality.
Evaluation focused on 512×512 text-to-image generation.

## License

This independent conversion is distributed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The download includes the license in `LICENSE.md`.
Iris Lite repacked the first 27 Qwen3 layers, updated the encoder configuration
and added the RDM variant to the transformer configuration.

See the [build recipe and shared installation](https://github.com/lorenzotumini/iris-lite/blob/main/docs/models.md#iris-lite-fast-v1)
and [MX330 evaluation](https://github.com/lorenzotumini/iris-lite/blob/main/docs/mx330-baseline-and-setup.md#rdm-prompt-and-resolution-checks).
