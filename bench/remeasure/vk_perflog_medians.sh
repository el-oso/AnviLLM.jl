#!/usr/bin/env bash
# Median per-dispatch GPU time of every MUL_MAT* dispatch kind in a llama.cpp Vulkan
# perf log (`GGML_VK_PERF_LOGGER=1 llama-bench ...`), over its timing blocks with the first
# (warm-up) block excluded. One line per dispatch kind, slowest first.
#
#   bench/remeasure/vk_perflog_medians.sh vulkan_perflog.log
set -euo pipefail
grep -E "MUL_MAT" "$1" |
    sed -E 's/: ([0-9]+) x ([0-9.]+) us.*/\t\1\t\2/' |
    awk -F'\t' '{
        k = $1; n[k]++; v[k, n[k]] = $3; c[k] = $2
    } END {
        for (k in n) {
            m = n[k]; delete a
            for (i = 2; i <= m; i++) a[i - 1] = v[k, i]
            cnt = m - 1
            if (cnt < 1) continue
            asort(a)
            med = (cnt % 2) ? a[(cnt + 1) / 2] : (a[cnt / 2] + a[cnt / 2 + 1]) / 2
            printf "%9.2f us median  (blocks=%d, %s/token)  %s\n", med, cnt, c[k], k
        }
    }' | sort -k1 -rn
