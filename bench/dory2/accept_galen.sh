#!/usr/bin/env bash
# accept_galen.sh gpu OUTDIR TIMEOUT_S [MODEL:K:MODE ...]
# accept_galen.sh judge OUTDIR TIMEOUT_S [MODEL:K:MODE ...]
# Greedy agreement of AnviLLM with llama.cpp PR 32766 (build-hip, -ngl 99) on galen's GPU, judged against the Float64
# dory2 pass (bench/cuda/agree.jl), in two jobs:
# - gpu: one agree.jl generation run per configuration (AGREE_DEVICE=amdgpu) with AGREE_SAVE=OUTDIR/MODEL-kK-MODE, which
#   writes each first divergence there and stops before the Float64 passes. MODEL is q8_0, q4_k_m or bf16, K the loop
#   count, MODE per_loop or last_loop. The default is the acceptance matrix: q8_0 at k = 1..4 in both modes, then bf16
#   at k = 2 in both modes. AGREE_UBATCH (default 16, smaller than every prompt, so that last_loop chunks read the
#   shared cache) is llama.cpp's ubatch and AnviLLM's chunk; AGREE_NTOKENS (default 256) the tokens each engine
#   generates. The configurations run in turn inside one gpu_safe.sh call (MemoryMax=20G) under
#   `timeout -k 30 TIMEOUT_S`; each writes OUTDIR/MODEL-kK-MODE.log, and OUTDIR/agree.log has the whole run.
#   Submit it as an xcjob GPU job: xcjob submit -m 20 -t 12 --timing.
# - judge: `agree.jl --judge` on every OUTDIR/*/ whose `saved` list names divergences (a directory without the list
#   fails), on the CPU only (no GPU, no gpu_safe.sh). A configuration (the same list and default as gpu) whose run left
#   no `saved` list is reported, and fails the phase before anything is judged. It runs
#   under `timeout -k 30 TIMEOUT_S`; OUTDIR/judge.log has the run. Submit it as xcjob submit -m 20 -t 12 --timing.
#
# Before either: MemAvailable at least 24 GiB, `some avg10` of /proc/pressure/memory below 5 and swap use at most
# 12 GiB (exit 7 otherwise), and valid caches for AnviLLM (and for gpu its AMDGPU extension; exit 6 otherwise).
set -euo pipefail
[[ $# -ge 3 && ($1 == gpu || $1 == judge) ]] || { echo "usage: accept_galen.sh gpu|judge OUTDIR TIMEOUT_S [MODEL:K:MODE ...]" >&2; exit 2; }
phase=$1 out=$2 timeout_s=$3
shift 3
S=$HOME/Documents/claude/anvillm-scratch
M=$HOME/Documents/claude/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B
LIBGGML=$HOME/Documents/claude/llama.cpp-dory2/build-cpu/bin/libggml-base.so
cd "$(dirname "$0")/../.."
mkdir -p "$out"

avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
pressure=$(awk '/^some/{sub("avg10=", "", $2); print $2}' /proc/pressure/memory)
swap=$(awk '/SwapTotal/{t=$2} /SwapFree/{f=$2} END{print int((t - f) / 1048576)}' /proc/meminfo)
echo "MemAvailable $avail GiB, memory pressure (some avg10) $pressure, swap used $swap GiB"
[[ $avail -ge 24 ]] || { echo "MemAvailable below 24 GiB"; exit 7; }
awk -v p="$pressure" 'BEGIN{exit !(p < 5)}' || { echo "memory pressure $pressure is not below 5"; exit 7; }
[[ $swap -le 12 ]] || { echo "swap use above 12 GiB"; exit 7; }

configs=("$@")
if [[ ${#configs[@]} -eq 0 ]]; then
    for k in 1 2 3 4; do configs+=("q8_0:$k:per_loop" "q8_0:$k:last_loop"); done
    configs+=("bf16:2:per_loop" "bf16:2:last_loop")
fi

if [[ $phase == judge ]]; then
    # A configuration whose GPU run saved nothing (it failed before writing its `saved` list) is reported, and fails
    # the phase before anything is judged.
    missing=0
    for c in "${configs[@]}"; do
        IFS=: read -r model k mode <<< "$c"
        [[ -f "$out/$model-k$k-$mode/saved" ]] || { echo "== $model-k$k-$mode: its GPU run saved nothing"; missing=1; }
    done
    [[ $missing == 0 ]] || exit 1
    AGREE_DEVICE=cpu julia +1.13 --startup-file=no --project=bench -e '
        using AnviLLM
        Base.isprecompiled(Base.PkgId(AnviLLM)) || (println("AnviLLM is not precompiled"); exit(6))
        println("precompiled")' || exit 6
    rc=0
    timeout -k 30 "$timeout_s" bash -c '
        set -euo pipefail
        for d in "$1"/*/; do
            [[ -f "$d"saved ]] || { echo "== $d: no saved list (not an AGREE_SAVE directory)"; exit 1; }
            [[ -s "$d"saved ]] || { echo "== $d: no divergences"; continue; }
            echo "== $d $(date +%T)"
            t0=$(date +%s)
            AGREE_DEVICE=cpu ANVILLM_LIBGGML_BASE=$2 julia +1.13 --startup-file=no --threads=12 --project=bench bench/cuda/agree.jl --judge "$d"
            echo "== $d done in $(( $(date +%s) - t0 )) s"
        done' _ "$out" "$LIBGGML" > "$out/judge.log" 2>&1 || rc=$?
    grep -hE '^(==|VERDICT)' "$out/judge.log"
    echo rc=$rc
    exit $rc
fi

# Loading compiles any stale cache; the AMDGPU extension's precompile workload runs on the GPU, so this runs under
# gpu_safe.sh too, with a timeout of 215 s (estimate 170 s: a full precompile of this environment took 142 s).
"$S/gpu_safe.sh" "$out/precompile.log" timeout -k 30 215 julia +1.13 --startup-file=no --project=bench -e '
    using AnviLLM, AMDGPU
    ext = Base.get_extension(AnviLLM, :AnviLLMAMDGPUExt)
    isnothing(ext) && (println("AnviLLMAMDGPUExt not loaded"); exit(6))
    bad = filter(!Base.isprecompiled, [Base.PkgId(AnviLLM), Base.PkgId(ext)])
    isempty(bad) || (println("not precompiled: ", bad); exit(6))
    println("precompiled")' || { tail -5 "$out/precompile.log"; exit 6; }

# The timed part: every configuration in turn; stops at the first that fails.
runner=$(mktemp)
cat > "$runner" << EOF
set -euo pipefail
for c in ${configs[*]}; do
    IFS=: read -r model k mode <<< "\$c"
    case \$model in q8_0) file=$M-Q8_0.gguf ;; q4_k_m) file=$M-Q4_K_M.gguf ;; bf16) file=$M-BF16.gguf ;; *) echo "unknown model \$model"; exit 2 ;; esac
    echo "== \$model k=\$k \$mode \$(date +%T)"
    t0=\$(date +%s)
    AGREE_DEVICE=amdgpu AGREE_LOOPS=\$k AGREE_LOOP_KV=\$mode AGREE_UBATCH=${AGREE_UBATCH:-16} AGREE_SAVE=$out/\$model-k\$k-\$mode \
        LLAMA_COMPLETION=$HOME/Documents/claude/llama.cpp-dory2/build-hip/bin/llama-completion ANVILLM_LIBGGML_BASE=$LIBGGML \
        julia +1.13 --startup-file=no --threads=12 --project=bench bench/cuda/agree.jl "\$file" ${AGREE_NTOKENS:-256} 2>&1 | tee "$out/\$model-k\$k-\$mode.log"
    echo "== \$model k=\$k \$mode done in \$((\$(date +%s) - t0)) s"
done
EOF
rc=0
"$S/gpu_safe.sh" "$out/agree.log" timeout -k 30 "$timeout_s" bash "$runner" || rc=$?
rm -f "$runner"
grep -q 'Precompiling' "$out/agree.log" && { echo "precompilation inside the timed run"; rc=8; }
echo rc=$rc
exit $rc
