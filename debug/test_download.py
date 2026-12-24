#!/usr/bin/env python3
"""Exercise both downloader CLIs with tiny local files and no network or model dependencies."""

import hashlib
import os
import pickle
import zipfile
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
DECODER = "taef2.safetensors"
PIN = "701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a"
ENCODER = "text_encoder/model.safetensors"
WEIGHTS = "transformer/diffusion_pytorch_model.safetensors"
SHARED = [ENCODER, "tokenizer/tokenizer.json", "vae/diffusion_pytorch_model.safetensors"]

# The fake curl and Hub module implement only the file transport. A missing
# fixture simulates a transfer interrupted after writing a partial file.
TRANSPORT = """#!/usr/bin/env python3
from pathlib import Path
import os
import sys

if Path("no-links").exists():
    def unsupported(*args):
        raise OSError("Hard links unavailable")
    os.link = unsupported

def fetch(repo, name, revision, path):
    with open("requests", "a") as log:
        print(repo, revision, name, file=log)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'partial')
    if repo in ("black-forest-labs/FLUX.2-klein-4B", "Tongyi-MAI/Z-Image-Turbo"):
        path.write_bytes(b'{"weight_map":{}}')
    else:
        path.write_bytes((Path("fixtures") / repo / name).read_bytes())
    return str(path)

def hf_hub_download(repo, name, *, revision, local_dir, token):
    return fetch(repo, name, revision, Path(local_dir) / name)

def snapshot_download(repo, *, local_dir, **kwargs):
    fetch(repo, "model_index.json", "main", Path(local_dir) / "model_index.json")
    return local_dir

if __name__ == "__main__":
    repo, tail = sys.argv[-1].split("/resolve/")
    revision, name = tail.split("/", 1)
    fetch(repo.split("huggingface.co/")[1], name, revision, Path(sys.argv[sys.argv.index("-o")+1]))
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


class DownloadTests:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache" / "iris-lite" / DECODER
        self.log = self.root / "requests"
        self.out = self.root / "my models"
        self.fast = self.out / "iris-lite-fast"
        self.quality = self.out / "iris-lite-quality"
        self.remote = self.root / "fixtures" / "lorenzotumini"
        self.decoder = self.root / "fixtures" / "madebyollin" / "taef2" / DECODER
        self.decoder.parent.mkdir(parents=True)
        self.decoder.write_bytes(b"tiny decoder")
        for model in (self.fast, self.quality):
            folder = self.remote / model.name
            lines = []
            for name in [*SHARED, "model_index.json", "transformer/config.json", WEIGHTS]:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                data = (name if name in SHARED else model.name + name).encode()
                path.write_bytes(data)
                lines.append(f"{sha(data)}  {name}\n")
            (folder / "SHA256SUMS").write_text("".join(lines))
        (self.root / "huggingface_hub.py").write_text(TRANSPORT)
        curl = self.root / "curl"
        curl.write_text(TRANSPORT)
        curl.chmod(0o755)
        # Substitute only the decoder digest in disposable copies. Neither
        # production downloader allows the pinned checksum to be overridden.
        src = (ROOT / self.script).read_text(encoding="utf-8")
        self.assertIn(PIN, src)
        (self.root / self.script).write_text(src.replace(PIN, sha(self.decoder.read_bytes())))

    def download(self, *args, fail=False):
        self.log.write_text("")
        env = dict(os.environ, XDG_CACHE_HOME=str(self.root / "cache"),
                   PATH=str(self.root) + os.pathsep + os.environ["PATH"], HF_TOKEN="")
        cmd = ["bash" if self.script.endswith(".sh") else sys.executable, self.script, *args]
        result = subprocess.run(cmd, cwd=self.root, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode != 0, fail, result.stdout)
        return self.log.read_text().splitlines()

    def test_upstream_model_selection(self):
        self.download("zimage-turbo")
        self.assertFalse(self.cache.exists())
        self.download("4b")
        self.assertEqual(self.cache.read_bytes(), self.decoder.read_bytes())

    def test_individual_models_share_taef2(self):
        requests = self.download("quality", "-o", self.quality)
        self.assertEqual(self.cache.read_bytes(), self.decoder.read_bytes())
        self.assertEqual(sum(r.endswith(" " + DECODER) for r in requests), 1)
        requests = self.download("fast", "-o", self.fast)
        self.assertFalse(any(r.endswith(" " + DECODER) for r in requests))
        self.cache.unlink()
        requests = self.download("fast", "-o", self.fast)
        self.assertEqual(self.cache.read_bytes(), self.decoder.read_bytes())
        self.assertEqual(len(requests), 2)  # Manifest and missing TAEF2

    def test_bundle(self):
        requests = self.download("lite", "-o", self.out)
        for name in SHARED:
            self.assertEqual(sum(r.endswith(" " + name) for r in requests), 1)
            self.assertTrue((self.fast / name).samefile(self.quality / name))
        self.assertFalse((self.fast / WEIGHTS).samefile(self.quality / WEIGHTS))
        self.assertEqual(self.cache.read_bytes(), self.decoder.read_bytes())
        self.assertIn(f"madebyollin/taef2 bd244ebfe4398c84fbf312a2f1c868c676b500e3 {DECODER}", requests)
        self.assertEqual(len(self.download("lite", "-o", self.out)), 2)  # Only the manifests

    def test_existing_fast_and_interruption(self):
        self.download("fast", "-o", self.fast)
        source = self.remote / self.quality.name / WEIGHTS
        data = source.read_bytes()
        source.unlink()
        self.download("lite", "-o", self.out, fail=True)
        self.assertFalse((self.quality / WEIGHTS).exists())
        self.assertFalse((self.quality / "SHA256SUMS").exists())
        self.assertTrue((self.quality / ENCODER).samefile(self.fast / ENCODER))
        source.write_bytes(data)
        requests = self.download("lite", "-o", self.out)
        self.assertFalse(any(r.endswith(ENCODER) for r in requests))

    def test_existing_quality_without_hard_links(self):
        self.download("quality", "-o", self.quality)
        (self.root / "no-links").touch()
        link = self.root / "ln"
        link.write_text("#!/bin/sh\nexit 1\n")
        link.chmod(0o755)
        requests = self.download("lite", "-o", self.out)
        for name in SHARED:
            src, dst = self.quality / name, self.fast / name
            self.assertFalse(src.samefile(dst))
            self.assertEqual(src.read_bytes(), dst.read_bytes())
            self.assertFalse(any(r.endswith(" " + name) for r in requests))

    def test_bad_update_preserves_shared_weight(self):
        self.download("lite", "-o", self.out)
        manifest = self.remote / self.fast.name / "SHA256SUMS"
        good = manifest.read_text()
        manifest.write_text(good.replace(sha(ENCODER.encode()), sha(b"new weight")))
        self.download("fast", "-o", self.fast, fail=True)
        self.assertTrue((self.quality / ENCODER).samefile(self.fast / ENCODER))
        self.assertEqual((self.fast / ENCODER).read_bytes(), ENCODER.encode())
        self.assertEqual((self.fast / "SHA256SUMS").read_text(), good)
        manifest.write_text(good + f"{sha(b'bad')}  ../escape\n")
        self.download("fast", "-o", self.fast, fail=True)
        self.assertFalse((self.out / "escape").exists())
        manifest.write_text("")
        self.download("fast", "-o", self.fast, fail=True)

    def test_x2plus(self):
        # A local, deliberately out-of-order archive exercises both entry
        # points without downloading the model or installing torch.
        source = self.root / "example.pth"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("archive/data.pkl", pickle.dumps(["20", "10"], protocol=2))
            archive.writestr("archive/data/10", b"second")
            archive.writestr("archive/data/20", b"first")
        py = (ROOT / "download_model.py").read_text()
        for key, value in (("X2PLUS_URL", source.as_uri()),
                           ("X2PLUS_SHA256", sha(source.read_bytes())),
                           ("X2PLUS_PACKED", sha(b"firstsecond"))):
            line = next(line for line in py.splitlines() if line.startswith(key + " ="))
            py = py.replace(line, f"{key} = {value!r}")
        (self.root / "download_model.py").write_text(py)
        self.download("x2plus")
        target = self.cache.parent / "x2plus.bin"
        self.assertEqual(target.read_bytes(), b"firstsecond")
        self.download("x2plus", "-o", self.out)
        self.assertEqual((self.out / "x2plus.bin").read_bytes(), target.read_bytes())
        source.write_bytes(b"corrupt")
        self.download("x2plus")
        target.write_bytes(b"old")
        self.download("x2plus", fail=True)
        self.assertEqual(target.read_bytes(), b"old")

    def test_decoder(self):
        self.download("taef2")
        self.assertEqual(self.download("taef2"), [])
        self.cache.write_bytes(b"old")
        self.decoder.write_bytes(b"corrupt")
        self.download("taef2", fail=True)
        self.assertEqual(self.cache.read_bytes(), b"old")


class ShellDownloads(DownloadTests, unittest.TestCase):
    script = "download_model.sh"


class PythonDownloads(DownloadTests, unittest.TestCase):
    script = "download_model.py"


if __name__ == "__main__":
    unittest.main()
