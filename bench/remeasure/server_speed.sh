#!/bin/bash
# Decode speed through one server configuration, with server_speed.jl as the client.
#
#   bench/remeasure/server_speed.sh anvillm|llama plain|draft [depth_chars]
#
# anvillm: `anvillm serve` without or with `--draft`; llama: llama-server (Vulkan build) without
# or with `--spec-type draft-mtp`. DRAFTS (default 2) sets the proposals per cycle. Same model and
# draft files, Float16 caches. Starts the server, waits for /health, runs the client, stops the
# server.
# Needs the GPU otherwise idle.
set -u
kind=$1 mode=$2 depth=${3:-0}
root=$(cd "$(dirname "$0")/../.." && pwd)
models=/home/el_oso/Documents/claude/ornith15/models
llama=/home/el_oso/Documents/claude/llama.cpp/build-vulkan/bin
cpus=${CPUS:-0-5,12-17}
port=8097
drafts=${DRAFTS:-2}
ctx=$((depth / 3 + 4096))
vram=/sys/class/drm/card1/device/mem_info_vram_used
run=(systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 taskset -c "$cpus")
if [ "$kind" = anvillm ]; then
    args=(serve $models/Qwen3.8-27B-pi-Q4_K_M.gguf --port $port --ctx $ctx)
    [ "$mode" = draft ] && args+=(--draft $models/mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf --draft-max $drafts)
    "${run[@]}" ~/.julia/bin/anvillm "${args[@]}" > /dev/null 2>&1 &
else
    args=(-m $models/Qwen3.8-27B-pi-Q4_K_M.gguf -ngl 99 -fa on -ctk f16 -ctv f16 -c $ctx -np 1 -t 6 --host 127.0.0.1 --port $port)
    [ "$mode" = draft ] && args+=(--spec-type draft-mtp -md $models/mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf --spec-draft-n-max $drafts)
    LD_LIBRARY_PATH=$llama "${run[@]}" $llama/llama-server "${args[@]}" > /tmp/llama-server-$mode.log 2>&1 &
fi
server=$!
trap 'kill $server 2>/dev/null' EXIT
until curl -s --max-time 2 http://127.0.0.1:$port/health | grep -q '"ok"'; do
    kill -0 $server 2>/dev/null || { echo "server exited"; exit 1; }
    sleep 2
done
echo "$kind $mode drafts=$drafts depth_chars=$depth vram=$(($(cat $vram) / 1048576)) MiB"
taskset -c "$cpus" julia --project=$root/AnviLLMServer $root/bench/remeasure/server_speed.jl http://127.0.0.1:$port $depth
kill $server
wait $server 2>/dev/null
until [ "$(cat $vram)" -lt 400000000 ]; do sleep 1; done
