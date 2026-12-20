# Alternative FLUX.2 quantization recipes

Use [Quality](quality.md) or [Fast](fast.md) for normal inference.
These recipes reproduce intermediate experiments on the original
distilled Klein 4B model. Run them from the Iris Lite directory on Linux
or WSL. Choose a new output directory for each comparison.

## Compact transformer with a BF16 encoder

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

## Optional INT8 Qwen3 encoder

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
switching encoder precision. [Encoder measurements](encoder-and-vae.md#int8-qwen3-weights)

## Optional INT8 double-block attention weights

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
The [attention measurements](quantization.md#int8-double-block-attention-weights)
cover the size reduction and changes in output. Peak RAM depends on
image dimensions, workspace size and how many mapped pages stay resident.

## Experimental INT8 sidecars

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
