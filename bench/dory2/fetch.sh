#!/usr/bin/env bash
# fetch.sh [--probe] [DIR]
# Downloads the BF16 GGUF of NVIDIA-Nemotron-Labs-Dory2.0-4B into DIR (default ~/Documents/claude/models/dory2),
# resuming a partial file, and checks its size and sha256 (EXPECT_SHA overrides the expected hash). Run it as an xcjob
# job: it writes 8.2 GB. A file that already has the full size is only verified.
# The download first times a 100 MiB range, prints the full download's estimate and a timeout of estimate + 25 %,
# and runs under that timeout. --probe stops after printing the estimate.
set -euo pipefail
name=NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
size=8243634912
url="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/$name"

main() {
    local probe=0
    [[ ${1:-} == --probe ]] && { probe=1; shift; }
    local dir=${1:-$HOME/Documents/claude/models/dory2}
    local sha=${EXPECT_SHA:-9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17}
    mkdir -p "$dir"
    local have=0
    [[ -f $dir/$name ]] && have=$(stat -c %s "$dir/$name")
    if (( have != size )); then
        local rate est
        rate=$(curl -L --fail -s -r 0-104857599 -o /dev/null -w '%{speed_download}' "$url")
        est=$(( (size - have) / ${rate%.*} + 1 ))
        echo "probe: ${rate%.*} bytes/s; full download estimate ${est} s, timeout $(( est * 5 / 4 )) s"
        (( probe )) && return 0
        timeout -k 30 $(( est * 5 / 4 )) curl -L --fail -C - -o "$dir/$name" "$url"
    elif (( probe )); then
        echo "$name is already complete"
        return 0
    fi
    [[ $(stat -c %s "$dir/$name") -eq $size ]] || { echo "fetch.sh: $name is not $size bytes" >&2; return 1; }
    echo "$sha  $name" | (cd "$dir" && sha256sum --check -)
}

set +e; (set -e; main "$@"); rc=$?; echo rc=$rc; exit $rc
