#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "This packaged demo requires Linux x86_64. See README for other builds." >&2
    exit 1
fi
cache="${XDG_CACHE_HOME:-$HOME/.cache}/amd-inference-harness"
mkdir -p "$cache"
exec 9>"$cache/setup.lock"
flock 9
stage=$(mktemp -d "$cache/setup.XXXXXX")
trap 'rm -rf "$stage"' EXIT
fetch() {
    local url=$1 digest=$2 file=$3
    if [[ -f "$file" ]] && echo "$digest  $file" | sha256sum --check --status; then return; fi
    curl -fL --retry 3 --connect-timeout 15 --max-time 600 "$url" -o "$stage/download"
    echo "$digest  $stage/download" | sha256sum --check
    mv "$stage/download" "$file"
}
release=https://github.com/ggml-org/llama.cpp/releases/download/b12800
model=https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c
backend=cpu
device=none
asset=llama-b12800-bin-ubuntu-x64.tar.gz
digest=5cdb713ff7ba383095308139e7a27ac2f68781e2999253c9ff343543d8fa4426
if [[ ${1:-} == --vulkan ]]; then
    shift
    backend=vulkan
    asset=llama-b12800-bin-ubuntu-vulkan-x64.tar.gz
    digest=daac51e306d5522f9f75d95d7fbb4469adfb523816edf118eacef479e857e5ae
fi
runtime="$cache/b12800-$backend"
fetch "$release/$asset" "$digest" "$cache/$asset"
if [[ ! -x "$runtime/llama-server" ]]; then
    mkdir "$stage/runtime"
    tar xzf "$cache/$asset" --strip-components=1 -C "$stage/runtime"
    mv "$stage/runtime" "$runtime"
fi
if [[ $backend == vulkan ]]; then
    devices=$("$runtime/llama-server" --list-devices 2>&1) || { echo "$devices" >&2; exit 1; }
    device=$(awk '/^[[:space:]]*Vulkan[0-9]+:/ && /AMD|Radeon/ { sub(/:$/, "", $1); print $1; exit }' <<< "$devices")
    if [[ -z $device ]]; then
        echo "$devices" >&2
        echo "No AMD Vulkan device detected. Check the Radeon driver with vulkaninfo --summary." >&2
        exit 1
    fi
    echo "Selected AMD device: $device"
fi
fetch "$model/SmolLM2-135M-Instruct-Q4_K_M.gguf" 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d "$cache/smol.gguf"
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
if ! .venv/bin/python -c 'import aiohttp; from importlib.metadata import version; v=tuple(map(int,version("aiohttp").split(".")[:2])); assert (3,12) <= v < (4,0)' 2>/dev/null; then
    .venv/bin/python -m pip install 'aiohttp>=3.12,<4'
fi
rm -rf "$stage"
trap - EXIT
flock -u 9
exec 9>&-
exec .venv/bin/python -m amd_harness.launch --server "$runtime/llama-server" \
    --model "$cache/smol.gguf" --device "$device" --threads 2 "$@"
