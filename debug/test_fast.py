#!/usr/bin/env python3
"""Check an installed Fast model and its companion Quality directory."""

import argparse
import os
import struct
import subprocess
import tempfile
from pathlib import Path


def check_schedules(binary, fast, quality, folder):
    """Exercise startup and REPL state without generating more images."""
    for model, args, expected in (
        (fast, ["--steps", "3", "--detail"], "require Iris Lite Quality"),
        (fast, ["--progressive", "balanced"], "distilled FLUX.2"),
        (fast, ["--progressive", "preview"], "distilled FLUX.2"),
        (quality, ["--progressive", "preview", "--steps", "2"], "exactly 4 steps"),
        (quality, ["--progressive", "preview", "-n", "unused"], "external noise"),
        (quality, ["--progressive", "refined", "--steps", "3"], "exactly 4 steps"),
        (quality, ["--progressive", "unknown"], "balanced or refined"),
        (quality, ["--progressive", "refined", "--linear"], "another schedule"),
        (quality, ["--progressive", "balanced", "--detail"], "either"),
        (quality, ["--progressive", "balanced", "-n", "unused"], "external noise"),
        (quality, ["--composition"], "exactly 3 steps"),
        (quality, ["--detail", "--steps", "2"], "exactly 3 steps"),
        (quality, ["--steps", "3", "--composition", "--detail"], "either"),
        (quality, ["--linear", "--steps", "3", "--detail"], "another schedule"),
        (quality, ["--composition", "--power-alpha", "2", "--steps", "3"], "another schedule"),
    ):
        result = subprocess.run([binary, "-d", model, *args], input="!quit\n",
                                capture_output=True, text=True, env=dict(os.environ, HOME=str(folder)))
        assert result.returncode != 0 and expected in result.stderr, result

    commands = "!composition\n!detail\n!steps 0\n!composition\n!steps 3\n!detail\n!quit\n"
    result = subprocess.run([binary, "-d", quality, "--steps", "3", "--composition"],
                            input=commands, capture_output=True, text=True,
                            env=dict(os.environ, HOME=str(folder)), check=True)
    schedules = [s for s in result.stdout.splitlines() if s.startswith("Schedule: ")]
    assert schedules == ["Schedule: composition", "Schedule: sigmoid (default)",
                         "Schedule: detail", "Schedule: sigmoid (default)",
                         "Schedule: detail"], result
    assert result.stderr.count("exactly 3 steps") == 1, result

    commands = "!progressive refined\n!progressive off\n!progressive preview\n!steps 3\n!quit\n"
    result = subprocess.run([binary, "-d", quality, "--progressive", "balanced"],
                            input=commands, capture_output=True, text=True,
                            env=dict(os.environ, HOME=str(folder)), check=True)
    schedules = [s for s in result.stdout.splitlines() if s.startswith("Schedule: ")]
    assert schedules == ["Schedule: progressive balanced", "Schedule: progressive refined",
                         "Schedule: sigmoid (default)", "Schedule: progressive preview",
                         "Schedule: sigmoid (default)"], result


def check_progressive_session(binary, quality, folder):
    """Keep the first prediction, discard the next seed, then save the selection."""
    kept = folder / "kept.png"
    commands = ("!progressive preview\n!explore 2 a small silver fox\n"
                f"invalid\ns\nd\n!save {kept}\n!quit\n")
    result = subprocess.run([binary, "-d", quality, "-W", "192", "-H", "160"],
                            input=commands, capture_output=True, text=True, check=True,
                            env=dict(os.environ, HOME=str(folder), TERM="dumb"))
    assert result.stderr.count("[d]iscard >") == 3, result
    assert "Keeping preview" in result.stderr and "Discarded" in result.stderr, result
    assert result.stdout.count("Done ->") == 1 and "(ref $1)" in result.stdout, result
    assert struct.unpack(">II", kept.read_bytes()[16:24]) == (96, 80), result


def check(binary, fast, quality, shared):
    for model in (fast, quality):
        if not (model / "model_index.json").is_file():
            raise SystemExit(f"Missing model in {model}. Run ./download_model.sh lite or specify model directories.")

    def run(model, *args, fail=False):
        result = subprocess.run([binary, "-d", model, "-v", *args],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if (result.returncode != 0) != fail:
            raise RuntimeError(result.stdout)
        return result.stdout

    if shared:
        for directory in ("text_encoder", "tokenizer", "vae"):
            for path in (fast / directory).iterdir():
                if path.name != "taef2.safetensors":
                    assert not path.is_symlink() and path.samefile(quality / directory / path.name), path
        for name in ("config.json", "diffusion_pytorch_model.safetensors"):
            assert not (fast / "transformer" / name).samefile(quality / "transformer" / name)

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        check_schedules(binary, fast, quality, folder)
        prompt = " ".join(["cat"] * 36)  # 36 single tokens plus 12 template tokens
        exact = folder / "exact.f32"
        over = folder / "over.f32"
        normal = folder / "quality.f32"
        output = folder / "result.png"
        info = run(fast, "-p", prompt, "--save-embeddings", exact)
        assert "Iris Lite Fast" in info and "Steps: 1\n" in info and "truncated" not in info, info
        assert exact.stat().st_size == 48 * 7680 * 4
        info = run(fast, "-p", prompt + " cat", "--save-embeddings", over)
        assert "truncated" in info and over.stat().st_size == exact.stat().st_size, info
        # Counts include the FLUX.2 chat template. Exercise both transitions
        # with real tokenization and retain the shortest file for generation.
        for tokens, rows in ((128, 128), (129, 256), (257, 512)):
            text = " ".join(["cat"] * (tokens - 12))
            dest = normal if rows == 128 else folder / f"{rows}.f32"
            info = run(quality, "-p", text, "--save-embeddings", dest)
            assert f"Text context: {tokens} tokens, {rows} rows" in info and "truncated" not in info, info
            assert "Steps: 4\n" in info and dest.stat().st_size == rows * 7680 * 4, info
        original = folder / "original.f32"
        info = run(quality, "--text-context", "512", "-p", prompt, "--save-embeddings", original)
        assert "48 tokens, 512 rows" in info and original.stat().st_size == 512 * 7680 * 4, info
        info = run(quality, "--text-context", "512", "-e", normal, "-o", output, fail=True)
        assert "saved context" in info and not output.exists(), info
        info = run(fast, "--text-context", "512", "-p", prompt, "-o", output, fail=True)
        assert "--text-context" in info and not output.exists(), info
        info = run(fast, "--text-context", "adaptive", "-p", prompt, "-o", output, fail=True)
        assert "Adaptive text context" in info and not output.exists(), info
        info = run(fast, "-e", normal, "-o", output, fail=True)
        assert "Expected 48 embedding rows" in info and not output.exists(), info
        info = run(fast, "--base", "-p", prompt, "-o", output, fail=True)
        assert "--base" in info and not output.exists(), info
        info = run(fast, "--save-predictions", "-e", exact, "-o", output, fail=True)
        assert "multi-step FLUX.2" in info and not output.exists(), info
        info = run(fast, "-e", exact, "--seed", "42", "-o", output)
        assert "Steps: 1\n" in info and struct.unpack(">II", output.read_bytes()[16:24]) == (512, 512), info
        # Exercise the Quality transformer with the saved prompt at minimal resolution.
        output = folder / "quality.test.png"
        info = run(quality, "-e", normal, "--seed", "42", "-W", "64", "-H", "64",
                   "--save-steps", "--save-predictions", "-o", output)
        assert "Steps: 4\n" in info and struct.unpack(">II", output.read_bytes()[16:24]) == (64, 64), info
        for kind in ("step", "prediction"):
            paths = sorted(folder.glob(f"quality.test-{kind}-*.png"))
            assert paths == [folder / f"quality.test-{kind}-{i}.png" for i in range(1, 4)], info
            for path in paths:
                data = path.read_bytes()
                assert struct.unpack(">II", data[16:24]) == (64, 64) and b"iris:seed\x0042" in data
        assert (folder / "quality.test-step-1.png").read_bytes() != (
            folder / "quality.test-prediction-1.png").read_bytes()
        check_progressive_session(binary, quality, folder)
    print("Fast and Quality profile checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fast", type=Path)
    parser.add_argument("quality", type=Path)
    parser.add_argument("--binary", default="./iris")
    parser.add_argument("--shared", action="store_true", help="Also check hard links")
    args = parser.parse_args()
    check(args.binary, args.fast, args.quality, args.shared)
