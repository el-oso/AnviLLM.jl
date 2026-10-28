#!/bin/bash
# llama.cpp prompt and decode speed and VRAM at long context, to compare with longctx.jl.
#
#   bench/remeasure/longctx_llamacpp.sh <hip|vulkan> <pp|tg> <31b|26b|qwen27b> <length>...
#
# pp: `llama-bench -p L -n 0`; tg: `llama-bench -p 0 -n 32 -d L`. Flash attention, key and
# value caches of types CTK and CTV (default f16; another type adds `_<k>_<v>` to the name),
# micro-batch 512. One repetition (a repetition is minutes at these lengths). The
# peak of /sys/class/drm/card1/device/mem_info_vram_used, sampled every 0.2 s over the run
# with the baseline before it subtracted, is written beside the JSON as <name>.vram.
# Runs on CPUS (default 0-5,12-17, one CCD) with THREADS threads (default 6). Run with the GPU
# otherwise idle.
set -u
build=$1 kind=$2 model=$3
shift 3
case $build in hip) dir=build ;; vulkan) dir=build-vulkan ;; esac
case $model in
    31b) file=gemma-4-31B-it-qat-UD-Q4_K_XL.gguf ;;
    26b) file=gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf ;;
    qwen27b) file=Qwen3.8-27B-pi-Q4_K_M.gguf ;;
esac
bin=/home/el_oso/Documents/claude/llama.cpp/$dir/bin
cpus=${CPUS:-0-5,12-17}
out=$(dirname "$0")/../results/longctx
mkdir -p "$out"
vram=/sys/class/drm/card1/device/mem_info_vram_used
for L in "$@"; do
    ctk=${CTK:-f16} ctv=${CTV:-f16}
    tag=$([ "$ctk$ctv" = f16f16 ] || echo "_${ctk}_${ctv}")
    name=$out/llamacpp_${build}_${model}${tag}_${kind}_$L
    if [ "$kind" = pp ]; then args="-p $L -n 0"; else args="-p 0 -n 32 -d $L"; fi
    base=$(cat $vram)
    ( peak=0; while :; do v=$(cat $vram); [ "$v" -gt "$peak" ] && peak=$v; echo $((peak - base)) > "$name.vram"; sleep 0.2; done ) &
    sampler=$!
    LD_LIBRARY_PATH=$bin taskset -c "$cpus" $bin/llama-bench -m /home/el_oso/Documents/claude/ornith15/models/$file \
        $args -ngl 99 -fa 1 -ctk $ctk -ctv $ctv -t ${THREADS:-6} -b 2048 -ub 512 -mmp 0 -r 1 -o json > "$name.json" 2> "$name.err"
    echo "exit $?" >> "$name.err"
    kill $sampler; wait $sampler 2>/dev/null
    echo "$name: $(tail -1 "$name.err") vram_delta=$(cat "$name.vram")"
done
