#!/bin/bash
set -e

show_usage() {
    echo "Iris Lite Model Downloader"
    echo ""
    echo "Usage: $0 MODEL [--token TOKEN] [--output-dir DIR]"
    echo ""
    echo "Compact INT8 models (recommended for low-memory systems):"
    echo ""
    echo "  lite          Quality + Fast with shared files (10.66 GiB) and cached TAEF2"
    echo "  quality       Iris Lite Quality (FLUX.2 Klein 4B INT8, 4 steps, t2i + edit, 6.87 GiB)"
    echo "  fast          Iris Lite Fast (Klein 4B RDM INT8, 1 step, t2i only, 6.87 GiB)"
    echo "  taef2         FLUX.2 image encoder and decoder only (10.7 MB)"
    echo "  x2plus        Optional Quality 2x upscaler (67 MB, shared cache)"
    echo ""
    echo "All FLUX.2 downloads include TAEF2 in the shared cache."
    echo "For lite, DIR is the parent of both model folders."
    echo "For quality, fast and taef2, DIR is the destination directory."
    echo ""
    echo "Original BF16 models:"
    echo ""
    echo "  4b            Distilled 4B (4 steps, fast, ~16 GB disk)"
    echo "  4b-base       Base 4B (50 steps, CFG, higher quality, ~16 GB disk)"
    echo "  9b            Distilled 9B (4 steps, higher quality, non-commercial, ~30 GB disk)"
    echo "  9b-base       Base 9B (50 steps, CFG, highest quality, non-commercial, ~30 GB disk)"
    echo "  zimage-turbo  Z-Image-Turbo 6B (8 NFE / 9 scheduler steps, Apache 2.0, ~22 GB disk)"
    echo "  flux3         FLUX.3 Image Klein 5.6B (16 steps, Kommunity license, ~21 GB disk)"
    echo "  flux3-base    FLUX.3 Image Klein Base 5.6B (50 steps, CFG, Kommunity license, ~21 GB disk)"
    echo ""
    echo "By default this implementation uses mmap() so inference is often"
    echo "possible with less RAM than the model size."
    echo ""
    echo "If this is your first time, we suggest downloading \"quality\":"
    echo "  $0 quality"
    exit "${1:-1}"
}

# Need at least one argument
if [ $# -lt 1 ]; then
    show_usage
fi

# First positional argument is the model name
MODEL="$1"
ORG="black-forest-labs"
FLUX3=""
shift

# Map model name to repo and output directory
case "$MODEL" in
    -h|--help)
        show_usage 0
        ;;
    x2plus)
        # Reuse the standard-library ZIP extractor. Never send HF_TOKEN to GitHub.
        exec python3 "$(dirname "$0")/download_model.py" x2plus "$@"
        ;;
    lite|quality|fast|taef2)
        OUT=""
        ;;
    4b)
        REPO="FLUX.2-klein-4B"
        OUT="./flux-klein-4b"
        ;;
    4b-base)
        REPO="FLUX.2-klein-base-4B"
        OUT="./flux-klein-4b-base"
        ;;
    9b)
        REPO="FLUX.2-klein-9B"
        OUT="./flux-klein-9b"
        ;;
    9b-base)
        REPO="FLUX.2-klein-base-9B"
        OUT="./flux-klein-9b-base"
        ;;
    zimage-turbo)
        ORG="Tongyi-MAI"
        REPO="Z-Image-Turbo"
        OUT="./zimage-turbo"
        ;;
    flux3)
        REPO="flux-3-image-klein"
        OUT="./flux-3-klein"
        FLUX3=1
        ;;
    flux3-base)
        REPO="flux-3-image-klein-base"
        OUT="./flux-3-klein-base"
        FLUX3=1
        ;;
    *)
        echo "Unknown model: $MODEL"
        echo ""
        show_usage
        ;;
esac

# Parse remaining arguments
TOKEN=""
while [ $# -gt 0 ]; do
    case "$1" in
        --token|-t)
            [ -n "$2" ] || show_usage
            TOKEN="$2"
            shift
            ;;
        --output-dir|-o)
            case "$MODEL" in lite|quality|fast|taef2) ;; *) show_usage ;; esac
            [ -n "$2" ] || show_usage
            OUT="$2"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo ""
            show_usage
            ;;
    esac
    shift
done

# Try to find token from environment
if [ -z "$TOKEN" ] && [ -n "$HF_TOKEN" ]; then
    TOKEN="$HF_TOKEN"
fi

if [ -n "$TOKEN" ]; then
    echo "Using authentication token"
fi

# Helper function to download with optional auth
dl() {
    local rc=0
    if [ -n "$TOKEN" ]; then
        curl -fL -H "Authorization: Bearer $TOKEN" -o "$1" "$2" || rc=$?
    else
        curl -fL -o "$1" "$2" || rc=$?
    fi
    if [ $rc -ne 0 ]; then
        echo ""
        echo "Error: failed to download $(basename "$1")"
        echo "URL: $2"
        echo ""
        if [[ "$MODEL" == lite || "$MODEL" == taef2 || "$MODEL" == fast || "$MODEL" == quality ]]; then
            echo "Rerun the same command to reuse verified files."
        elif [ -z "$TOKEN" ]; then
            echo "This may be a gated model that requires authentication."
            echo "  1. Accept the license at https://huggingface.co/$ORG/$REPO"
            echo "  2. Get your token from https://huggingface.co/settings/tokens"
            echo "  3. Run: $0 $MODEL --token YOUR_TOKEN"
            echo "  Or set the HF_TOKEN env var"
        else
            echo "Authentication failed (HTTP 403). Possible causes:"
            echo "  - Token may be invalid or expired"
            echo "  - You may need to accept the license first:"
            echo "    https://huggingface.co/$ORG/$REPO"
            echo "  - The repository name may not exist (check spelling)"
        fi
        exit 1
    fi
}

# Stage beside the destination so replacement never writes through a hard link.
verified() {
    [ -f "$1" ] && [ ! -L "$1" ] && [[ $("${hash[@]}" "$1") == "$2 "* ]]
}

install_file() {
    local file="$1" expected="$2" target="$out/$1" source="$peer/$1"
    if [ -L "$target" ] || [ -d "$target" ] || [ -L "$(dirname "$target")" ]; then
        echo "Error: unexpected link or directory at $target" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$target")"
    # Either model may already be installed. Share only matching components.
    if [[ -n "$peer" && "$file" =~ ^(text_encoder|tokenizer|vae)/ &&
          ! "$target" -ef "$source" && ! -L "$(dirname "$source")" ]] &&
          verified "$source" "$expected"; then
        if ! ln "$source" "$tmp/file" 2>/dev/null; then
            echo "Hard links unavailable, using a separate copy of $file." >&2
            verified "$target" "$expected" && return 0
            cp "$source" "$tmp/file"
        fi
    elif verified "$target" "$expected"; then
        echo "$file: already verified"
        return 0
    else
        echo "Downloading $file..."
        dl "$tmp/file" "$base/$file"
        if ! verified "$tmp/file" "$expected"; then
            echo "Error: checksum mismatch for $file" >&2
            exit 1
        fi
    fi
    mv "$tmp/file" "$target"
}

install_compact() (
    local kind="$1" out="$2" peer="$3" tmp base file expected
    echo "Installing $kind in $out..."
    mkdir -p "$out"
    tmp=$(mktemp -d "$out/.download.XXXXXX")
    trap 'rm -f "$tmp/file" "$tmp/SHA256SUMS"; rmdir "$tmp"' EXIT
    if [ "$kind" = taef2 ]; then
        base="https://huggingface.co/madebyollin/taef2/resolve/bd244ebfe4398c84fbf312a2f1c868c676b500e3"
        install_file taef2.safetensors 701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a
        echo "TAEF2 ready in $out"
        exit 0
    fi

    base="https://huggingface.co/lorenzotumini/iris-lite-$kind/resolve/main"
    dl "$tmp/SHA256SUMS" "$base/SHA256SUMS"
    # Validate the remote file list before using it to construct local paths.
    entry='^[0-9a-f]{64}  (README\.md|LICENSE\.md|model_index\.json|(text_encoder|tokenizer|transformer|vae)/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)$'
    if LC_ALL=C grep -Evq "$entry" "$tmp/SHA256SUMS"; then
        echo "Error: malformed SHA256SUMS." >&2
        exit 1
    fi
    for file in model_index.json transformer/config.json transformer/diffusion_pytorch_model.safetensors \
                text_encoder/model.safetensors tokenizer/tokenizer.json vae/diffusion_pytorch_model.safetensors; do
        if ! cut -c 67- "$tmp/SHA256SUMS" | grep -Fxq "$file"; then
            echo "Error: SHA256SUMS missing $file" >&2
            exit 1
        fi
    done
    while read -r expected file || [ -n "$file" ]; do
        install_file "$file" "$expected"
    done < "$tmp/SHA256SUMS"
    mv "$tmp/SHA256SUMS" "$out/SHA256SUMS"
    echo "Done. -> $out"
)

case "$MODEL" in
    lite|quality|fast|taef2|4b|4b-base|9b|9b-base)
        if command -v sha256sum >/dev/null 2>&1; then
            hash=(sha256sum)
        elif command -v shasum >/dev/null 2>&1; then
            hash=(shasum -a 256)
        else
            echo "Error: install sha256sum or shasum to verify the model." >&2
            exit 1
        fi
        case "$XDG_CACHE_HOME" in
            /*) cache="$XDG_CACHE_HOME/iris-lite" ;;
            *)  cache="$HOME/.cache/iris-lite" ;;
        esac
        ;;
esac

case "$MODEL" in
    lite|quality|fast)
        if [ "$MODEL" = lite ]; then
            root="${OUT:-.}"
            quality="$root/iris-lite-quality"
            fast="$root/iris-lite-fast"
            install_compact quality "$quality" "$fast"
            install_compact fast "$fast" "$quality"
        else
            install_compact "$MODEL" "${OUT:-./iris-lite-$MODEL}" ""
        fi
        install_compact taef2 "$cache" ""
        exit 0
        ;;
    taef2) install_compact taef2 "${OUT:-$cache}" ""; exit 0 ;;
    4b|4b-base|9b|9b-base) install_compact taef2 "$cache" "" ;;
esac

echo "Downloading $REPO..."
BASE="https://huggingface.co/$ORG/$REPO/resolve/main"

if [ -n "$FLUX3" ]; then
    # FLUX.3 ships a modular pipeline index and keeps the tokenizer in text_encoder/
    mkdir -p "$OUT"/{text_encoder,transformer,vae}
    dl "$OUT/modular_model_index.json" "$BASE/modular_model_index.json"
    TOK_DIR="text_encoder"
    TOK_FILES="chat_template.json merges.txt tokenizer.json tokenizer_config.json vocab.json"
else
    mkdir -p "$OUT"/{text_encoder,tokenizer,transformer,vae}
    # model_index.json (needed for autodetection)
    dl "$OUT/model_index.json" "$BASE/model_index.json"
    TOK_DIR="tokenizer"
    TOK_FILES="added_tokens.json chat_template.jinja merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json"
fi

# text_encoder (Qwen3 - ~8GB for 4B, ~16GB for 9B)
dl "$OUT/text_encoder/config.json" "$BASE/text_encoder/config.json"
dl "$OUT/text_encoder/generation_config.json" "$BASE/text_encoder/generation_config.json"
dl "$OUT/text_encoder/model.safetensors.index.json" "$BASE/text_encoder/model.safetensors.index.json"

# Discover and download all safetensors shards from the index
SHARDS=$(python3 -c "
import json, sys
try:
    with open('$OUT/text_encoder/model.safetensors.index.json') as f:
        idx = json.load(f)
    shards = sorted(set(idx['weight_map'].values()))
    for s in shards:
        print(s)
except:
    # Fallback: assume 2 shards
    print('model-00001-of-00002.safetensors')
    print('model-00002-of-00002.safetensors')
" 2>/dev/null)

for shard in $SHARDS; do
    dl "$OUT/text_encoder/$shard" "$BASE/text_encoder/$shard"
done

# tokenizer
for f in $TOK_FILES; do
    dl "$OUT/$TOK_DIR/$f" "$BASE/$TOK_DIR/$f"
done

# transformer
dl "$OUT/transformer/config.json" "$BASE/transformer/config.json"

# Try to download transformer index (sharded models like 9B)
# Fall back to single file for non-sharded models (4B)
TF_INDEX="$OUT/transformer/diffusion_pytorch_model.safetensors.index.json"
curl -fL ${TOKEN:+-H "Authorization: Bearer $TOKEN"} -o "$TF_INDEX" \
    "$BASE/transformer/diffusion_pytorch_model.safetensors.index.json" 2>/dev/null || rm -f "$TF_INDEX"

if [ -f "$TF_INDEX" ]; then
    # Sharded: discover and download all shards
    TF_SHARDS=$(python3 -c "
import json
with open('$TF_INDEX') as f:
    idx = json.load(f)
shards = sorted(set(idx['weight_map'].values()))
for s in shards:
    print(s)
" 2>/dev/null)
    for shard in $TF_SHARDS; do
        dl "$OUT/transformer/$shard" "$BASE/transformer/$shard"
    done
else
    # Single file (4B distilled/base)
    dl "$OUT/transformer/diffusion_pytorch_model.safetensors" "$BASE/transformer/diffusion_pytorch_model.safetensors"
fi

# vae (~168 MB)
dl "$OUT/vae/config.json" "$BASE/vae/config.json"
dl "$OUT/vae/diffusion_pytorch_model.safetensors" "$BASE/vae/diffusion_pytorch_model.safetensors"

echo "Done. -> $OUT"
