#!/usr/bin/env bash
# gpu_job.sh TIMEOUT_S CMD...
# Runs CMD on wintermute's GPU under a timeout. Meant to run inside `flock ~/.xcjob/gpu0.lock`
# (an xcjob job), so that one GPU job runs at a time.
#
# Exit codes: 5 when the card is in use by another process (memory used above 256 MiB or a
# compute process listed), 3 while GPU_STOP exists, 2 on a usage error; otherwise the
# command's. GPU_STOP is written when the kernel log shows a new NVRM Xid line after the
# start; remove it by hand once the card has been inspected.
set -uo pipefail
env_dir="$HOME/Documents/claude/anvillm-cuda-env"
[[ $# -ge 2 && $1 =~ ^[0-9]+$ ]] || { echo "usage: gpu_job.sh TIMEOUT_S CMD..." >&2; exit 2; }
timeout_s=$1
shift
if [[ -e $env_dir/GPU_STOP ]]; then
    echo "gpu_job: $env_dir/GPU_STOP exists; inspect the card, then remove it" >&2
    exit 3
fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
if (( used > 256 )) || [[ -n $apps ]]; then
    echo "gpu_job: the card is in use: ${used} MiB used; compute processes: ${apps:-none}" >&2
    exit 5
fi
xids() { journalctl -k --no-pager 2>/dev/null | grep -c 'NVRM: Xid' || true; }
before=$(xids)
start=$SECONDS
timeout --kill-after=30 "$timeout_s" "$@"
rc=$?
after=$(xids)
if (( after > before )); then
    mkdir -p "$env_dir"
    echo "$(date -Is) $((after - before)) new NVRM Xid line(s) during: $*" >> "$env_dir/GPU_STOP"
    echo "gpu_job: new NVRM Xid lines in the kernel log; wrote $env_dir/GPU_STOP" >&2
fi
echo "gpu_job: elapsed $((SECONDS - start)) s"
echo "rc=$rc"
exit "$rc"
