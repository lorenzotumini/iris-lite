#!/usr/bin/env python3
"""Build Iris Lite Fast v1 from Quality v1 components and the pinned RDM transformer."""

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from pack_flux2_quality import ROOT, TRANSFORMER, finish_model, sha256, source_hashes

RDM_SHA = "bc2d793ef21301c9f8a46e1c78bdb39a5d203e9604e664c1507652c4c3ffe8a1"
PACKED_SHA = "704b7f2d32347612c24de7aec0b04961a7a302671c8a2864970094033d8b5056"
CONFIG = "transformer/config.json"


def tensor_names():
    """Map the pinned BFL checkpoint to the FLUX.2 names used by Iris."""
    for src, dst in [
        ("time_in.in_layer", "time_guidance_embed.timestep_embedder.linear_1"),
        ("time_in.out_layer", "time_guidance_embed.timestep_embedder.linear_2"),
        ("img_in", "x_embedder"), ("txt_in", "context_embedder"),
        ("final_layer.linear", "proj_out"),
        ("final_layer.adaLN_modulation.1", "norm_out.linear"),
    ]:
        yield src + ".weight", [dst + ".weight"]
    for mod in ("double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation"):
        yield mod + ".lin.weight", [mod + ".linear.weight"]
    for i in range(5):
        dst = f"transformer_blocks.{i}."
        for branch in ("img", "txt"):
            src = f"double_blocks.{i}.{branch}_"
            img = branch == "img"
            qkv = [f"to_{k}" if img else f"add_{k}_proj" for k in "qkv"]
            yield src + "attn.qkv.weight", [dst + "attn." + k + ".weight" for k in qkv]
            out = "to_out.0" if img else "to_add_out"
            yield src + "attn.proj.weight", [dst + "attn." + out + ".weight"]
            norm = "norm_" if img else "norm_added_"
            for name in ("query", "key"):
                yield src + f"attn.norm.{name}_norm.scale", [dst + "attn." + norm + name[0] + ".weight"]
            ff = "ff" if img else "ff_context"
            for j, k in ((0, "in"), (2, "out")):
                yield src + f"mlp.{j}.weight", [dst + ff + f".linear_{k}.weight"]
    for i in range(20):
        src = f"single_blocks.{i}."
        dst = f"single_transformer_blocks.{i}.attn."
        for name, key in (("linear1.weight", "to_qkv_mlp_proj"), ("linear2.weight", "to_out"),
                          ("norm.query_norm.scale", "norm_q"), ("norm.key_norm.scale", "norm_k")):
            yield src + name, [dst + key + ".weight"]


def convert_rdm(source, target):
    """Split QKV in the header. Only the final modulation needs reordered bytes."""
    names = {"model." + key: values for key, values in tensor_names()}
    with source.open("rb") as src, target.open("xb") as dst:
        length, = struct.unpack("<Q", src.read(8))
        data = json.loads(src.read(length))
        data.pop("__metadata__", None)
        if names.keys() != data.keys():
            raise ValueError("Unexpected RDM tensors")
        header = {}
        chunks = []
        start = src.tell()
        for key in sorted(data, key=lambda k: data[k]["data_offsets"][0]):
            tensor = data[key]
            lo, hi = tensor["data_offsets"]
            outputs = names[key]
            rows, *dims = tensor["shape"]
            width = (hi - lo) // len(outputs)
            if tensor["dtype"] != "BF16" or rows % len(outputs):
                raise ValueError(f"Unexpected RDM layout for {key}")
            for j, name in enumerate(outputs):
                header[name] = dict(dtype="BF16", shape=[rows // len(outputs), *dims],
                                    data_offsets=[lo + j * width, lo + (j + 1) * width])
            # BFL stores shift then scale. Iris expects scale then shift.
            if outputs == ["norm_out.linear.weight"]:
                chunks.extend([((lo + hi) // 2, width // 2), (lo, width // 2)])
            else:
                chunks.append((lo, hi - lo))

        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 64)
        dst.write(struct.pack("<Q", len(blob)))
        dst.write(blob)
        for offset, size in chunks:
            src.seek(start + offset)
            while size:
                buf = src.read(min(size, 4 << 20))
                if not buf:
                    raise ValueError("Truncated RDM checkpoint")
                dst.write(buf)
                size -= len(buf)


def install_components(quality, model, copy):
    # Use only known files. Never trust paths in a downloaded checksum manifest.
    files = {k: v for k, v in source_hashes().items()
             if k != TRANSFORMER and not k.startswith("text_encoder/model-")}
    files["text_encoder/config.json"] = "a8ed7e9ceccc67d0940f5a2dd35ce867eb122f6b2f9febe05cbbaa29403f3278"
    files["text_encoder/model.safetensors"] = "f925d213d7c7f4022cb36967e31f3ae8c22385a3988a4d6e25cd504b39bce9dd"
    for name, expected in files.items():
        src = (quality / name).resolve(strict=True)
        dst = model / name
        if sha256(src) != expected:
            raise ValueError(f"Expected Quality v1 component: {name}")
        dst.parent.mkdir(exist_ok=True)
        if name == CONFIG:
            config = json.loads(src.read_bytes())
            config["iris_lite_variant"] = "flux2-klein-4b-rdm-v1"
            dst.write_bytes((json.dumps(config, indent=2) + "\n").encode())
        elif not copy and name.startswith(("text_encoder/", "tokenizer/", "vae/")):
            try:
                os.link(src, dst)
            except OSError as exc:
                raise OSError("Cannot share files with Quality. Use --copy for independent files.") from exc
        else:
            shutil.copyfile(src, dst)


def build(quality, source, destination, copy=False):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new destination: {destination}")
    print("Checking RDM transformer...", flush=True)
    digest = sha256(source)
    if digest not in (RDM_SHA, PACKED_SHA):
        raise ValueError("Expected the pinned BF16 RDM or Fast v1 INT8 transformer. See docs/models.md.")
    quantizer = ROOT / "iris-quantize"
    if digest == RDM_SHA and not quantizer.is_file():
        raise FileNotFoundError("Run 'make iris-quantize' first")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        model = Path(temp) / "iris-lite-fast"
        model.mkdir()
        print("Checking and installing Quality v1 components...", flush=True)
        install_components(quality, model, copy)
        if digest == PACKED_SHA:
            shutil.copyfile(source, model / TRANSFORMER)
        else:
            print("Converting RDM to compact INT8...", flush=True)
            bf16 = Path(temp) / "rdm.safetensors"
            convert_rdm(source, bf16)
            subprocess.run([quantizer, "--compact-attention", model / TRANSFORMER, bf16], check=True)
        finish_model(model, destination, ROOT / "models" / "fast")
    print(f"Iris Lite Fast v1 is ready in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quality", type=Path, help="Quality v1 directory")
    parser.add_argument("transformer", type=Path, help="BF16 RDM or prepacked Fast v1 transformer file")
    parser.add_argument("destination", type=Path, help="New directory for Fast")
    parser.add_argument("--copy", action="store_true", help="Copy shared files instead of hard-linking them")
    args = parser.parse_args()
    try:
        build(args.quality, args.transformer, args.destination, args.copy)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
