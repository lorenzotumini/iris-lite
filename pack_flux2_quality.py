#!/usr/bin/env python3
"""Build Iris Lite Quality v1 from the original distilled FLUX.2 Klein 4B model."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from pack_flux2_encoder import pack_encoder


ROOT = Path(__file__).resolve().parent
RECIPE = ROOT / "models" / "quality"
TRANSFORMER = "transformer/diffusion_pytorch_model.safetensors"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes():
    lines = (RECIPE / "source.sha256").read_text(encoding="ascii").splitlines()
    return {name: digest for digest, name in (line.split() for line in lines)}


def finish_model(model, destination, card):
    for name in ("README.md", "LICENSE.md"):
        text = ((card if name == "README.md" else RECIPE) / name).read_text(encoding="utf-8")
        (model / name).write_bytes(text.encode("utf-8"))

    print("Writing SHA256SUMS...", flush=True)
    files = sorted(p for p in model.rglob("*") if p.is_file())
    with (model / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as sums:
        for path in files:
            sums.write(f"{sha256(path)}  {path.relative_to(model).as_posix()}\n")
    model.rename(destination)


def build(source, destination):
    quantizer = ROOT / "iris-quantize"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new destination: {destination}")
    if not quantizer.is_file():
        raise FileNotFoundError("Run 'make iris-quantize' first")

    # Pin the precise upstream release, including the tokenizer and VAE.
    # Never copy a source directory wholesale: it may contain local artifacts.
    inputs = source_hashes()
    shards = (source / "text_encoder").glob("model*.safetensors")
    if any(p.relative_to(source).as_posix() not in inputs for p in shards):
        raise ValueError("Unexpected text encoder shard. Use a clean Klein 4B source directory.")
    print("Checking original FLUX.2 Klein 4B files...", flush=True)
    for name, expected in inputs.items():
        if sha256(source / name) != expected:
            raise ValueError(f"Source checksum mismatch for {name}. See docs/quality.md for the pinned revision.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        model = Path(temp) / "iris-lite-quality"
        model.mkdir()
        # Pack the encoder first so its temporary BF16 file is gone before
        # the transformer is written.
        pack_encoder(source / "text_encoder", model / "text_encoder", int8=True)
        for name in inputs:
            if name.startswith("text_encoder/") or name == TRANSFORMER:
                continue
            target = model / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source / name, target)
        subprocess.run([quantizer, "--compact-attention", model / TRANSFORMER,
                        source / TRANSFORMER], check=True)
        finish_model(model, destination, RECIPE)
    print(f"Iris Lite Quality v1 is ready in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original BF16 model directory")
    parser.add_argument("destination", type=Path, help="New directory for the standalone model")
    args = parser.parse_args()
    try:
        build(args.source, args.destination)
    except (OSError, KeyError, ValueError, TypeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
