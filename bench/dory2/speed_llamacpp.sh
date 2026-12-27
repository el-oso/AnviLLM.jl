#!/usr/bin/env bash
# speed_llamacpp.sh MODEL.gguf PROMPT_DIR [LLAMA_COMPLETION]
# llama.cpp PR 32766's speed on the prompts of bench/dory2/speed.jl (PROMPT_DIR/prompt64.txt, prompt512.txt and
# prompt1000.txt, which speed.jl writes) at k = 1..4 in both recurrent KV modes:
#   llama-completion -f PROMPT -n 256 --temp 0 -no-cnv -ngl 99 -c 2048 -lv 4
#       --override-kv dory2.num_loops=int:K,dory2.recurrent_kv_cache_mode=str:MODE
# `-lv 4` shows the library's log: both overrides must appear in it, and the prompt-eval and
# eval lines that llama-completion's common_perf_print writes (from llama_perf_context) are parsed from it. The prompt-eval token count must equal the prompt's (dory2 adds no BOS). One line per
# run: the prompt length, prompt tok/s, eval tok/s and the number of eval runs (fewer than 255 when generation stops at
# an end-of-generation token). llama-completion's warm-up run precedes each timed run. LLAMA_COMPLETION defaults to
# ~/Documents/claude/ext-build/llama.cpp-dory2/build/bin/llama-completion.
set -euo pipefail
# The perf lines are parsed with a decimal point.
export LC_ALL=C
[[ $# -ge 2 ]] || { echo "usage: speed_llamacpp.sh MODEL.gguf PROMPT_DIR [LLAMA_COMPLETION]" >&2; exit 2; }
model=$1 dir=$2
bin=${3:-$HOME/Documents/claude/ext-build/llama.cpp-dory2/build/bin/llama-completion}
[[ -x $bin ]] || { echo "$bin is missing" >&2; exit 2; }
log=$(mktemp)
trap 'rm -f "$log"' EXIT
for mode in per_loop last_loop; do
    for k in 1 2 3 4; do
        for n in 64 1000 512; do
            prompt=$dir/prompt$n.txt
            [[ -f $prompt ]] || { echo "$prompt is missing; run speed.jl first" >&2; exit 2; }
            "$bin" -m "$model" -f "$prompt" -n 256 --temp 0 -no-cnv -ngl 99 -c 2048 -t 4 -lv 4 \
                --override-kv "dory2.num_loops=int:$k,dory2.recurrent_kv_cache_mode=str:$mode" > "$log" 2>&1 ||
                { tail -20 "$log" >&2; exit 1; }
            for key in dory2.num_loops dory2.recurrent_kv_cache_mode; do
                grep -q "Using metadata override.*'$key'" "$log" || { echo "k=$k $mode: the log does not show the override of $key" >&2; exit 1; }
            done
            pe=$(grep -E 'common_perf_print: prompt eval time' "$log") || { echo "k=$k $mode: no prompt eval line" >&2; grep -n 'time =' "$log" >&2; exit 1; }
            ev=$(grep -E 'common_perf_print: +eval time' "$log") || { echo "k=$k $mode: no eval line" >&2; exit 1; }
            ntok=$(sed -E 's/.*\/ +([0-9]+) tokens.*/\1/' <<< "$pe")
            [[ $ntok == "$n" ]] || { echo "k=$k $mode: llama.cpp evaluated $ntok prompt tokens, not $n" >&2; exit 1; }
            pps=$(sed -E 's/.*, +([0-9.]+) tokens per second.*/\1/' <<< "$pe")
            runs=$(sed -E 's/.*\/ +([0-9]+) runs.*/\1/' <<< "$ev")
            tgs=$(sed -E 's/.*, +([0-9.]+) tokens per second.*/\1/' <<< "$ev")
            echo "llama.cpp k=$k $mode prompt $n: prompt $pps tok/s; eval $tgs tok/s over $runs runs"
        done
    done
done
