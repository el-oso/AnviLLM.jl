#!/usr/bin/env bash
# fetch.sh [DIR]
# Downloads the BF16 GGUF of NVIDIA-Nemotron-Labs-Dory2.0-4B into DIR (default ~/Documents/claude/models/dory2),
# resuming a partial file, and checks its size and sha256. Run it as an xcjob job: it writes 8.2 GB.
set -euo pipefail
dir=${1:-$HOME/Documents/claude/models/dory2}
name=NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
size=8243634912
sha=9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17
mkdir -p "$dir"
curl -L --fail -C - -o "$dir/$name" "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/$name"
[[ $(stat -c %s "$dir/$name") -eq $size ]] || { echo "fetch.sh: $name is not $size bytes" >&2; exit 1; }
echo "$sha  $name" | (cd "$dir" && sha256sum --check -)
