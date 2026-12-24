#!/usr/bin/env python3
"""Offline 2x upscale checks. Use installed x2plus weights when available."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, PngImagePlugin

binary = str(Path(sys.argv[1]).resolve())


def run(*args, fail=False, **settings):
    result = subprocess.run([binary, "-q", *args], env=dict(os.environ, **settings),
                            capture_output=True, text=True)
    assert (result.returncode != 0) == fail, (args, result.stderr)
    return result.stderr


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src, dst = root / "input.png", root / "output.png"
    missing = str(root / "absent.bin")
    seed = PngImagePlugin.PngInfo()
    seed.add_text("iris:seed", "9223372036854775806")
    # Odd dimensions exercise reflection, cropping and non-square output.
    pixels = np.random.default_rng(42).integers(0, 256, (19, 13, 4), dtype=np.uint8)
    for count in range(1, 5):
        a = pixels[:, :, :count] if count > 1 else pixels[:, :, 0]
        Image.fromarray(a).save(src, pnginfo=seed, compress_level=0)
        run("--upscale", "fast", "-i", src, "-o", dst, IRIS_X2PLUS_PATH=missing)
        with Image.open(dst) as image:
            assert image.size == (26, 38)
            assert len(image.getbands()) == count
            assert image.info["iris:seed"] == "9223372036854775806"
            base = np.asarray(image).astype(int)

    previous = dst.read_bytes()
    for args in (["--upscale", "bad"], ["--upscale", "fast", "-i", src],
                 ["--upscale", "fast", "-p", "cat"], ["--upscale", "quality"]):
        run(*args, "-i", src, "-o", dst, fail=True, IRIS_X2PLUS_PATH=missing)
        assert dst.read_bytes() == previous

    cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
    if not cache.is_absolute():
        cache = Path.home() / ".cache"
    weights = Path(os.environ.get("IRIS_X2PLUS_PATH") or cache / "iris-lite/x2plus.bin")
    if weights.is_file():
        for cpu in ("0", "1"):
            run("--upscale", "quality", "-i", src, "-o", dst, IRIS_CUDA_OFFLOAD=cpu)
            with Image.open(dst) as image:
                assert image.size == (26, 38)
                assert image.info["iris:seed"] == "9223372036854775806"
                rgb = np.asarray(image).astype(int)
            delta = rgb - base
            assert np.all(delta[:, :, 3] == 0)
            assert np.array_equal(delta[:, :, :3], np.repeat(delta[:, :, :1], 3, axis=2))
            assert np.any(delta)
            assert not np.any(((rgb == 0) | (rgb == 255)) & (delta != 0))
            if cpu == "0":
                reference = rgb
            else:
                assert abs(rgb - reference).max() <= 1
        print("Quality checks passed")
    else:
        print("No x2plus weights installed, skipping network checks")
    print("Fast, PNG metadata and argument checks passed")
