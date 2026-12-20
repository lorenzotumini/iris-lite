# Model release checklist

Use this checklist for [Quality](quality.md) and [Fast](fast.md).
The source recipes, model cards and checksums describe specific v1
weights. Keep a record of the engine commit and the Hub revision used
for verification.

## Verified releases

| Model | Engine | Hugging Face revision | SHA-256 of `SHA256SUMS` |
| --- | --- | --- | --- |
| Quality v1 | `90c742d` | [f784a15](https://huggingface.co/lorenzotumini/iris-lite-quality/tree/f784a15bf6006d1d563d2c7fe2fab290c6ff249a) | `be5c53fd65ca20990df7ff80e2bf33c20d370da24a5edaac286669cf4ad8c71c` |
| Fast v1 | `90c742d` | [8437f75](https://huggingface.co/lorenzotumini/iris-lite-fast/tree/8437f7591f60ba65c4a6b6b5cd009446b96df398) | `1d6c91f73e04a9db483e8b7362977d1474a96e1ca6d5999d8fc06b3ba5a19a9d` |

## Prepare a release

1. Build from the pinned inputs in a clean directory. Confirm all
   `SHA256SUMS` entries. Check the model card, source attribution,
   license and configuration for the selected variant.
2. Run `make test` with the original Klein weights and compare Quality
   with the [reference results](quantization.md#iris-lite-quality-v1).
   For the pair, run `python3 debug/test_fast.py ./iris-lite-fast ./iris-lite-quality --shared`.
   Omit `--shared` for independent copies. Check generation with a fresh
   prompt and a saved embedding, as well as a Quality edit.
3. Review only the files for the intended release. The v1 packages
   contain the 17 files named in `SHA256SUMS` plus the manifest itself.
   Exclude caches, local credentials, optional TAEF2 weights, source
   checkpoints, sidecars and experiment outputs.

## Stage and verify

For a first release, use a private [Hub model repository](https://huggingface.co/new)
and a [token](https://huggingface.co/settings/tokens) with write access to
that repository. Sign in with `hf auth login`. Check the account with
`hf auth whoami`. Run the following in a shell from the project root.
Choose the matching directory and repository for each upload.

```bash
model=iris-lite-quality  # or iris-lite-fast
repo="lorenzotumini/$model"
(cd "$model" && sha256sum -c SHA256SUMS)
hf upload "$repo" "$model" . --commit-message "Release $model v1"
```

Record the resulting commit. Compare the remote file list, sizes and
SHA-256 digests with the release directory. Verify the small files and
model card as well. A clean download can be checked with the following
commands after setting `revision` to that commit.

```bash
check=$(mktemp -d)
hf download "$repo" --revision "$revision" --local-dir "$check"
(cd "$check" && sha256sum -c SHA256SUMS)
./iris -d "$check" -p "A red apple on a wooden table" -W 512 -H 512 --seed 123 -o "$check/apple.png"
```

Review the rendered card before switching visibility in repository
settings. Confirm unauthenticated access to the public model and its
files. For later versions, use a staging repo or branch so the public
installation remains usable during review.
