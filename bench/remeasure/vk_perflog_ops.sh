#!/usr/bin/env bash
# Per-token GPU time of every op in a llama.cpp Vulkan perf log (`GGML_VK_PERF_LOGGER=1
# llama-bench -p 0 -n N ...`): for each op kind, the median over the timing blocks (one per
# decoded token, the first excluded) of its summed time in the block, with its dispatches per
# block. One line per op kind, slowest first, then the median block total.
#
#   bench/remeasure/vk_perflog_ops.sh vulkan_perflog.log
set -euo pipefail
awk '
    function median(arr, cnt,   i, a, m) {
        m = 0; delete a
        for (i = 1; i <= cnt; i++) a[i] = arr[i]
        asort(a)
        return (cnt % 2) ? a[(cnt + 1) / 2] : (a[cnt / 2] + a[cnt / 2 + 1]) / 2
    }
    /^Vulkan Timings:/ { b++; next }
    /^Total time: / { tot[b] = $3; next }
    b > 0 && / x .* us = .* us/ {
        line = $0
        key = line; sub(/: [0-9]+ x .*/, "", key)
        rest = line; sub(/.*: /, "", rest)
        split(rest, f, " ")
        t[key, b] += f[6]; n[key, b] += f[1]; keys[key] = 1
    }
    END {
        for (k in keys) {
            c = 0
            for (i = 2; i <= b; i++) { c++; v[c] = t[k, i] + 0; w[c] = n[k, i] + 0 }
            printf "%10.1f us  %6.0f dispatches  %s\n", median(v, c), median(w, c), k
        }
        c = 0
        for (i = 2; i <= b; i++) { c++; v[c] = tot[i] + 0 }
        printf "%10.1f us  total (median of %d blocks)\n", median(v, c), c
    }' "$1" | sort -k1 -rn
