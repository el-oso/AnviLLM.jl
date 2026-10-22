#!/bin/bash
# Needle-in-a-haystack retrieval through /v1/chat/completions, greedy, thinking off.
#
#   bench/remeasure/needle.sh <port> <model-name> <text-file> <chars-per-token> <out.tsv> <tokens>...
#
# For each target prompt length (tokens) and each depth 10/50/90 %: the first
# tokens*chars-per-token characters of the text with "The secret passphrase is <w1> <w2> <w3>."
# inserted on its own line at that depth (at a line boundary), then a question asking for the
# passphrase. One TSV row per case: tokens depth passphrase PASS|FAIL prompt_tokens seconds answer.
# NEEDLE_EXTRA, a JSON object, replaces or adds request fields (for a model that reasons
# before it answers, e.g. {"reasoning_effort": "none"}).
set -u
port=$1 model=$2 text=$3 cpt=$4 out=$5
extra=${NEEDLE_EXTRA:-'{}'}
shift 5
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
words=(amber basalt cedar delta ember falcon granite harbor indigo juniper kestrel lantern meadow nectar orchid pepper quartz raven saffron thistle umber velvet willow yarrow zephyr)
seed=7
for T in "$@"; do
    for depth in 10 50 90; do
        RANDOM=$((seed++))
        pass="${words[RANDOM % ${#words[@]}]} ${words[RANDOM % ${#words[@]}]} ${words[RANDOM % ${#words[@]}]}"
        chars=$(awk -v t="$T" -v c="$cpt" 'BEGIN { printf "%d", t * c }')
        head -c "$chars" "$text" | head -n -1 > $tmp/filler.txt
        lines=$(wc -l < $tmp/filler.txt)
        at=$((lines * depth / 100))
        { head -n "$at" $tmp/filler.txt; echo "The secret passphrase is $pass."; tail -n +$((at + 1)) $tmp/filler.txt; } > $tmp/doc.txt
        jq -n --rawfile doc $tmp/doc.txt --arg model "$model" --argjson extra "$extra" \
            '{model: $model, temperature: 0, max_tokens: 64, chat_template_kwargs: {enable_thinking: false},
              messages: [{role: "user", content: ($doc + "\n\nThe text above contains one sentence of the form \"The secret passphrase is ...\". What is the secret passphrase? Answer with the three words only.")}]} + $extra' \
            > $tmp/req.json
        s=$(date +%s)
        curl -s --max-time 3000 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d @$tmp/req.json > $tmp/resp.json
        dt=$(($(date +%s) - s))
        ans=$(jq -r '.choices[0].message.content // "NO-ANSWER"' $tmp/resp.json | tr '\n\t' '  ')
        pt=$(jq -r '.usage.prompt_tokens // "?"' $tmp/resp.json)
        if [[ "${ans,,}" == *"$pass"* ]]; then r=PASS; else r=FAIL; fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$T" "$depth" "$pass" "$r" "$pt" "$dt" "$ans" | tee -a "$out"
    done
done
