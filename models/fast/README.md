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

# Iris Lite Fast

A one-step text-to-image model for [Iris Lite](https://github.com/lorenzotumini/iris-lite).
This community conversion uses [EPFL VITA's RDM transformer](https://huggingface.co/epfl-vita/flux2-klein-1step-rdm)
and the Qwen3 encoder, tokenizer and VAE from
[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B).
Iris Lite repacks the weights using the Quality INT8 recipe. The
transformer uses split double-block attention projections and the Iris
modulation order. Use the Iris Lite loader with Fast support.

## Generate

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
./download_model.sh fast
./iris -d iris-lite-fast -p "Watercolor of a yellow tram crossing a snowy square at dusk" \
  -W 512 -H 512 --seed 294 -o tram.png
```

The 6.87 GiB model includes the original VAE. Iris Lite's download scripts install the
[TAEF2 decoder](https://github.com/lorenzotumini/iris-lite#flux2-decoder-selection)
in the shared cache for faster generation. Keep the transformer config
with the weights so Iris selects one step and 48 text positions.

## Limits

Use short prompts. The 48 positions include 12 chat template tokens.
Late details can be truncated. Hands, lettering, object counts and geometry
can be unreliable. For editing or more complex subjects, use
[Iris Lite Quality](https://huggingface.co/lorenzotumini/iris-lite-quality).
The same seed can produce a different composition in Quality.
Evaluation focused on 512×512 text-to-image generation.

## License

This independent conversion is distributed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The download includes the license in `LICENSE.md`.
Iris Lite repacked the first 27 Qwen3 layers, updated the encoder configuration
and added the RDM variant to the transformer configuration.

See the [build recipe and shared installation](https://github.com/lorenzotumini/iris-lite/blob/main/docs/models.md)
and [MX330 evaluation](https://github.com/lorenzotumini/iris-lite/blob/main/docs/mx330-baseline-and-setup.md#rdm-prompt-and-resolution-checks).
