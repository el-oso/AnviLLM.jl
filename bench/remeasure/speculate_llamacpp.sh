#!/bin/bash
# llama.cpp's decode speed on Qwen3.8-27B without and with its draft-mtp speculative decoding
# (Vulkan build, Float16 cache, greedy), to compare with speculate.jl.
#
#   [MODEL=<gguf> MTP=<gguf>] bench/remeasure/speculate_llamacpp.sh [depth_chars]
#
# MODEL and MTP name files in the models directory (default Qwen3.8-27B and its separate MTP
# file); an empty MTP drafts with the model's own next-token-prediction block.
#
# One server per configuration (no drafts, then --spec-draft-n-max 1 and 2), each given the
# same chat prompt three times after an untimed warm-up; `depth_chars` characters of the
# repository's source text (about 3.2 per token) come first when given. Reports the median of
# the server's own `predicted_per_second` over 128 generated tokens, and the share of drafted
# tokens it accepted. Run with the GPU otherwise idle.
set -u
depth=${1:-0}
dir=/home/el_oso/Documents/claude/llama.cpp/build-vulkan/bin
models=/home/el_oso/Documents/claude/ornith15/models
src=$(dirname "$0")/../../src
port=8095
model=${MODEL:-Qwen3.8-27B-pi-Q4_K_M.gguf}
mtp=${MTP-mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf}
vram=/sys/class/drm/card1/device/mem_info_vram_used
question='Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.'
context=""
if [ "$depth" -gt 0 ]; then
    context=$(cat "$src"/*.jl | grep -v '^$' | head -c "$depth")
fi
body=$(jq -n --arg c "$context" --arg q "$question" \
    '{prompt: ("<|im_start|>user\n" + $c + "\n\n" + $q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), n_predict: 128, temperature: 0, seed: 1, cache_prompt: false, ignore_eos: true}')
for nmax in 0 1 2; do
    args=()
    [ "$nmax" -gt 0 ] && args=(--spec-type draft-mtp ${mtp:+-md $models/$mtp} --spec-draft-n-max $nmax)
    LD_LIBRARY_PATH=$dir taskset -c "${CPUS:-0-5,12-17}" $dir/llama-server -m $models/$model -ngl 99 -fa on -t ${THREADS:-6} \
        -ctk f16 -ctv f16 -c $((depth / 3 + 4096)) --host 127.0.0.1 --port $port "${args[@]}" > /dev/null 2>&1 &
    server=$!
    until curl -s --max-time 2 http://127.0.0.1:$port/health | grep -q '"ok"'; do sleep 2; done
    curl -s --max-time 900 http://127.0.0.1:$port/completion -d "$body" > /dev/null
    rates=() drafted=0 accepted=0
    for i in 1 2 3; do
        reply=$(curl -s --max-time 900 http://127.0.0.1:$port/completion -d "$body")
        rates+=($(echo "$reply" | jq '.timings.predicted_per_second'))
        drafted=$((drafted + $(echo "$reply" | jq '.timings.draft_n // 0')))
        accepted=$((accepted + $(echo "$reply" | jq '.timings.draft_n_accepted // 0')))
    done
    median=$(printf '%s\n' "${rates[@]}" | sort -n | sed -n 2p)
    echo "nmax=$nmax depth_chars=$depth: $median tok/s drafted=$drafted accepted=$accepted vram=$(($(cat $vram) / 1048576)) MiB"
    kill $server
    wait $server 2>/dev/null
    until [ "$(cat $vram)" -lt 400000000 ]; do sleep 1; done
done
