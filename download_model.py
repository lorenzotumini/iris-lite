#!/usr/bin/env python3
"""
Download Iris Lite and upstream model files from Hugging Face.

Usage:
    python download_model.py MODEL [--token TOKEN] [--output-dir DIR]

Requirements:
    pip install huggingface_hub

This downloads the VAE, transformer, and Qwen3 text encoder needed for inference.
"""

import argparse
import hashlib
import os
import re
import pickletools
import urllib.request
import zipfile
import shutil
import sys
import tempfile
from pathlib import Path

MODELS = {
    "quality": ("lorenzotumini/iris-lite-quality", "./iris-lite-quality"),
    "fast": ("lorenzotumini/iris-lite-fast", "./iris-lite-fast"),
    "4b": ("black-forest-labs/FLUX.2-klein-4B", "./flux-klein-4b"),
    "4b-base": ("black-forest-labs/FLUX.2-klein-base-4B", "./flux-klein-4b-base"),
    "9b": ("black-forest-labs/FLUX.2-klein-9B", "./flux-klein-9b"),
    "9b-base": ("black-forest-labs/FLUX.2-klein-base-9B", "./flux-klein-9b-base"),
    "zimage-turbo": ("Tongyi-MAI/Z-Image-Turbo", "./zimage-turbo"),
    "flux3": ("black-forest-labs/flux-3-image-klein", "./flux-3-klein"),
    "flux3-base": ("black-forest-labs/flux-3-image-klein-base", "./flux-3-klein-base"),
}

USAGE_TEXT = """\
Iris Lite Model Downloader

Usage: python download_model.py MODEL [--token TOKEN] [--output-dir DIR]

Compact INT8 models (recommended for low-memory systems):

  lite          Quality + Fast with shared files (10.66 GiB) and cached TAEF2
  quality       Iris Lite Quality (FLUX.2 Klein 4B INT8, 4 steps, t2i + edit, 6.87 GiB)
  fast          Iris Lite Fast (Klein 4B RDM INT8, 1 step, t2i only, 6.87 GiB)
  taef2         FLUX.2 image encoder and decoder only (10.7 MB)
  x2plus        Optional Quality 2x upscaler (67 MB, shared cache)

All FLUX.2 downloads include TAEF2 in the shared cache.
For lite, DIR is the parent of both model folders.
For other commands, DIR is the destination directory.

Original BF16 models:

  4b            Distilled 4B (4 steps, fast, ~16 GB disk)
  4b-base       Base 4B (50 steps, CFG, higher quality, ~16 GB disk)
  9b            Distilled 9B (4 steps, higher quality, non-commercial, ~30 GB disk)
  9b-base       Base 9B (50 steps, CFG, highest quality, non-commercial, ~30 GB disk)
  zimage-turbo  Z-Image-Turbo 6B (8 NFE / 9 scheduler steps, Apache 2.0, ~22 GB disk)
  flux3         FLUX.3 Image Klein 5.6B (16 steps, Kommunity license, ~21 GB disk)
  flux3-base    FLUX.3 Image Klein Base 5.6B (50 steps, CFG, Kommunity license, ~21 GB disk)

By default this implementation uses mmap() so inference is often
possible with less RAM than the model size.

If this is your first time, we suggest downloading "quality":
  python download_model.py quality"""


TAEF2_REVISION = "bd244ebfe4398c84fbf312a2f1c868c676b500e3"
TAEF2_SHA256 = "701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a"
COMPACT = ("quality", "fast", "lite", "taef2")


def read_manifest(path):
    required = {
        "model_index.json", "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors", "tokenizer/tokenizer.json",
        "vae/diffusion_pytorch_model.safetensors",
    }
    files = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if (not re.fullmatch(r"[a-f0-9]{64}", digest) or name in files or
                not re.fullmatch(r"README\.md|LICENSE\.md|model_index\.json|"
                                 r"(text_encoder|tokenizer|transformer|vae)/[\w][\w.-]*", name)):
            raise ValueError(f"Invalid SHA256SUMS entry: {line}")
        files[name] = digest
    missing = required - files.keys()
    if missing:
        raise ValueError("Missing from SHA256SUMS: " + ", ".join(sorted(missing)))
    return files


def verified(path, expected):
    if path.is_symlink() or not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def install_compact(kind, out, token, peer=None):
    from huggingface_hub import hf_hub_download

    print(f"Installing {kind} in {out}...")
    out.mkdir(parents=True, exist_ok=True)
    # Stage beside the destination so replacement never writes through a hard link.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        def fetch(name):
            print(f"Downloading {name}...", flush=True)
            hf_hub_download(repo, name, revision=revision, local_dir=tmp, token=token)
            return Path(tmp) / name

        if kind == "taef2":
            repo, revision = "madebyollin/taef2", TAEF2_REVISION
            files = {"taef2.safetensors": TAEF2_SHA256}
        else:
            repo, revision = MODELS[kind][0], "main"
            manifest = fetch("SHA256SUMS")
            files = read_manifest(manifest)

        for name, digest in files.items():
            dest = out / name
            if dest.is_symlink() or dest.parent.is_symlink() or dest.is_dir():
                raise ValueError(f"Unexpected link or directory at {dest}")
            dest.parent.mkdir(exist_ok=True)
            if peer and name.startswith(("text_encoder/", "tokenizer/", "vae/")):
                source = peer / name
                if (not source.parent.is_symlink() and source.is_file() and
                        not (dest.exists() and dest.samefile(source)) and verified(source, digest)):
                    staged = Path(tmp) / "shared"
                    try:
                        os.link(source, staged)
                    except OSError:
                        print(f"Hard links unavailable, using a separate copy of {name}.", file=sys.stderr)
                        if verified(dest, digest):
                            continue
                        shutil.copyfile(source, staged)
                    staged.replace(dest)
                    continue
            if verified(dest, digest):
                print(f"{name}: already verified")
                continue
            staged = fetch(name)
            if not verified(staged, digest):
                raise ValueError(f"Checksum mismatch for {name}")
            staged.replace(dest)
        if kind != "taef2":
            manifest.replace(out / "SHA256SUMS")
    print(f"{kind} ready in {out}")


def shared_cache():
    root = Path(os.environ.get("XDG_CACHE_HOME", ""))
    return (root if root.is_absolute() else Path.home() / ".cache") / "iris-lite"


def download_compact(args):
    if args.model == "lite":
        root = Path(args.output_dir or ".")
        quality, fast = root / "iris-lite-quality", root / "iris-lite-fast"
        install_compact("quality", quality, args.token, fast)
        install_compact("fast", fast, args.token, quality)
    elif args.model == "taef2":
        install_compact("taef2", Path(args.output_dir or shared_cache()), args.token)
        return
    else:
        install_compact(args.model, Path(args.output_dir or MODELS[args.model][1]), args.token)
    install_compact("taef2", shared_cache(), args.token)


X2PLUS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
X2PLUS_SHA256 = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"
X2PLUS_PACKED = "f864583efa5f03d679c5aa081e33bf389070c8c3dbf5d411fe1243b221f87a8c"


def install_x2plus(out):
    """Extract the pinned EMA tensors in network order without executing pickle."""
    out.mkdir(parents=True, exist_ok=True)
    target = out / "x2plus.bin"
    if verified(target, X2PLUS_PACKED):
        print(f"Already installed: {target}")
        return
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        source = Path(tmp) / "x2plus.pth"
        packed = Path(tmp) / target.name
        print(f"Downloading Real-ESRGAN x2plus to {out}...", flush=True)
        with urllib.request.urlopen(X2PLUS_URL, timeout=90) as response, source.open("wb") as f:
            shutil.copyfileobj(response, f)
        if not verified(source, X2PLUS_SHA256):
            raise ValueError("Invalid x2plus checkpoint checksum")
        # This specific archive stores one contiguous FP32 array per tensor.
        # Storage keys occur in graph order, unlike the ZIP directory.
        with zipfile.ZipFile(source) as z, packed.open("wb") as f:
            for op, key, _ in pickletools.genops(z.read("archive/data.pkl")):
                if op.name == "BINUNICODE" and key.isdecimal():
                    f.write(z.read("archive/data/" + key))
        if not verified(packed, X2PLUS_PACKED):
            raise ValueError("Invalid packed x2plus checksum")
        packed.replace(target)
    print(f"Installed {target}")


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith('-'):
        print(USAGE_TEXT)
        return 0 if sys.argv[1:] in (["-h"], ["--help"]) else 1

    parser = argparse.ArgumentParser(
        description='Download Iris Lite model files from HuggingFace'
    )
    parser.add_argument(
        'model',
        choices=[*MODELS, "lite", "taef2", "x2plus"],
        help='Model, lite bundle or taef2 image encoder and decoder'
    )
    parser.add_argument(
        '--output-dir', '-o',
        default=None,
        help='Output directory (default: auto based on model type)'
    )
    parser.add_argument(
        '--token', '-t',
        default=None,
        help='HuggingFace authentication token (for gated models like 9B)'
    )
    args = parser.parse_args()

    if args.model == "x2plus":
        try:
            install_x2plus(Path(args.output_dir or shared_cache()))
        except Exception as exc:
            print(f"Download failed: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Error: huggingface_hub not installed")
        print("Install with: pip install huggingface_hub")
        return 1

    args.token = args.token or os.environ.get('HF_TOKEN')
    if args.model in COMPACT:
        try:
            download_compact(args)
        except Exception as exc:
            print(f"Download failed: {exc}", file=sys.stderr)
            return 1
        return 0

    token = args.token

    repo_id, default_dir = MODELS[args.model]
    output_dir = Path(args.output_dir if args.output_dir else default_dir)

    print(f"Iris Lite Model Downloader")
    print("================================")
    print()
    print(f"Repository: {repo_id}")
    print(f"Output dir: {output_dir}")
    if token:
        print(f"Auth: using token")
    print()

    # Files to download - VAE, transformer, Qwen3 text encoder, and model metadata
    patterns = [
        "model_index.json",
        "modular_model_index.json",
        "vae/*.safetensors",
        "vae/*.json",
        "transformer/*.safetensors",
        "transformer/*.json",
        "text_encoder/*",
        "tokenizer/*",
    ]

    print("Downloading files...")
    print("(This may take a while depending on your connection)")
    print()

    try:
        model_dir = snapshot_download(
            repo_id,
            local_dir=str(output_dir),
            allow_patterns=patterns,
            ignore_patterns=["*.bin", "*.pt", "*.pth"],  # Skip pytorch format
            token=token,
        )
        if args.model in ("4b", "4b-base", "9b", "9b-base"):
            install_compact("taef2", shared_cache(), token)
        print()
        print(f"Download complete! Model saved to: {model_dir}")
        print()

        # Show file sizes
        vae_path = output_dir / "vae" / "diffusion_pytorch_model.safetensors"
        tf_path = output_dir / "transformer" / "diffusion_pytorch_model.safetensors"
        te_path = output_dir / "text_encoder"

        total_size = 0
        if vae_path.exists():
            vae_size = vae_path.stat().st_size
            total_size += vae_size
            print(f"  VAE:          {vae_size / 1024 / 1024:.1f} MB")
        if tf_path.exists():
            tf_size = tf_path.stat().st_size
            total_size += tf_size
            print(f"  Transformer:  {tf_size / 1024 / 1024 / 1024:.2f} GB")
        if te_path.exists():
            te_size = sum(f.stat().st_size for f in te_path.rglob("*") if f.is_file())
            total_size += te_size
            print(f"  Text encoder: {te_size / 1024 / 1024 / 1024:.2f} GB")

        if total_size > 0:
            print(f"  Total:        {total_size / 1024 / 1024 / 1024:.2f} GB")
        print()
        print("Usage:")
        print(f"  ./iris -d {output_dir} -p \"your prompt\" -W 512 -H 512 -o output.png")
        print()

    except Exception as e:
        error_msg = str(e)
        print(f"Error downloading: {e}")
        print()
        if '401' in error_msg or '403' in error_msg or 'auth' in error_msg.lower():
            print("Authentication required. For gated models (like 9B):")
            print("  1. Accept the license at https://huggingface.co/black-forest-labs/" +
                  repo_id.split('/')[-1])
            print("  2. Get your token from https://huggingface.co/settings/tokens")
            print(f"  3. Run: python download_model.py {args.model} --token YOUR_TOKEN")
            print("  Or set the HF_TOKEN env var")
        else:
            print("If you need to authenticate, run:")
            print("  huggingface-cli login")
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
