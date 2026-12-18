#!/usr/bin/env python3
"""Pack the Qwen3 layers used by FLUX.2 Klein into a new text_encoder directory."""

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path


# FLUX.2 takes hidden states 9, 18 and 27 (qwen3_output_layers in iris_qwen3.c).
FLUX2_LAYERS = 27


def encoder_shapes(config):
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    head = config["head_dim"]
    queries = config["num_attention_heads"] * head
    kv = config["num_key_value_heads"] * head
    yield "model.embed_tokens.weight", [config["vocab_size"], hidden]
    yield "model.norm.weight", [hidden]
    for layer in range(FLUX2_LAYERS):
        prefix = f"model.layers.{layer}."
        yield prefix + "input_layernorm.weight", [hidden]
        yield prefix + "post_attention_layernorm.weight", [hidden]
        yield prefix + "self_attn.q_norm.weight", [head]
        yield prefix + "self_attn.k_norm.weight", [head]
        yield prefix + "self_attn.q_proj.weight", [queries, hidden]
        yield prefix + "self_attn.k_proj.weight", [kv, hidden]
        yield prefix + "self_attn.v_proj.weight", [kv, hidden]
        yield prefix + "self_attn.o_proj.weight", [hidden, queries]
        yield prefix + "mlp.gate_proj.weight", [intermediate, hidden]
        yield prefix + "mlp.up_proj.weight", [intermediate, hidden]
        yield prefix + "mlp.down_proj.weight", [hidden, intermediate]


def pack_weights(source, output, config):
    required = dict(encoder_shapes(config))
    tensors = {"__metadata__": {"format": "pt"}}
    spans = []
    offset = 0
    for path in sorted(source.glob("model*.safetensors")):
        with path.open("rb") as shard:
            length = int.from_bytes(shard.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError(f"Invalid Safetensors header in {path}")
            header = json.loads(shard.read(length))
            size = path.stat().st_size
            for name, tensor in header.items():
                if name not in required:
                    continue
                if name in tensors:
                    raise ValueError(f"Duplicate tensor {name}")
                shape = required[name]
                if tensor["shape"] != shape or tensor["dtype"] != "BF16":
                    raise ValueError(f"Expected BF16 {name} with shape {shape}")
                start, end = tensor["data_offsets"]
                count = 2 * math.prod(shape)
                if start < 0 or end - start != count or 8 + length + end > size:
                    raise ValueError(f"Invalid data range for {name}")
                spans.append((path, 8 + length + start, count))
                tensors[name] = dict(tensor, data_offsets=[offset, offset + count])
                offset += count
    missing = required.keys() - tensors.keys()
    if missing:
        raise ValueError(f"Missing tensor {min(missing)}")

    header = json.dumps(tensors, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with output.open("xb") as packed:
        packed.write(len(header).to_bytes(8, "little"))
        packed.write(header)
        for path, start, count in spans:
            with path.open("rb") as shard:
                shard.seek(start)
                while count:
                    chunk = shard.read(min(count, 4 * 1024 * 1024))
                    if not chunk:
                        raise ValueError(f"Unexpected end of {path}")
                    packed.write(chunk)
                    count -= len(chunk)


def pack_encoder(source, destination, int8=False):
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config["model_type"] != "qwen3" or config["num_hidden_layers"] < FLUX2_LAYERS:
        raise ValueError("Expected a FLUX.2 Klein Qwen3 encoder")
    config["num_hidden_layers"] = FLUX2_LAYERS
    if int8:
        config["_iris_lite"] = f"Packed the first {FLUX2_LAYERS} Qwen3 layers with INT8 projections and token embeddings."
    if "layer_types" in config:
        config["layer_types"] = config["layer_types"][:FLUX2_LAYERS]
    if "max_window_layers" in config:
        config["max_window_layers"] = min(config["max_window_layers"], FLUX2_LAYERS)

    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        directory = Path(temp) / "text_encoder"
        directory.mkdir()
        output = directory / "model.safetensors"
        if int8:
            quantizer = Path(__file__).resolve().with_name("iris-quantize")
            if not quantizer.is_file():
                raise FileNotFoundError("Run 'make iris-quantize' before packing with --int8")
            original = Path(temp) / "encoder-bf16.safetensors"
            pack_weights(source, original, config)
            subprocess.run([quantizer, "--qwen3", output, original], check=True)
        else:
            pack_weights(source, output, config)
        (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if (source / "generation_config.json").is_file():
            shutil.copyfile(source / "generation_config.json", directory / "generation_config.json")
        directory.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8", action="store_true", help="Quantize the token table and projections")
    parser.add_argument("source", type=Path, help="Original BF16 text_encoder directory")
    parser.add_argument("destination", type=Path, help="New FLUX.2 text_encoder directory")
    args = parser.parse_args()
    try:
        pack_encoder(args.source, args.destination, args.int8)
    except (OSError, KeyError, ValueError, TypeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
