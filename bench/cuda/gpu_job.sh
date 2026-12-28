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
# --kill-after needs GNU timeout: uutils' timeout 0.2.2 sends the TERM but never the KILL, so a program that does not
# exit on TERM outlives the job and keeps its lock.
tmo=$(command -v gnutimeout || command -v timeout)
"$tmo" --version 2>/dev/null | grep -q 'GNU coreutils' || { echo "gpu_job: needs GNU timeout (gnutimeout or timeout); found ${tmo:-none}" >&2; exit 2; }
if [[ -e $env_dir/GPU_STOP ]]; then
    echo "gpu_job: $env_dir/GPU_STOP exists; inspect the card, then remove it" >&2
    exit 3
fi
if ! used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ') ||
    [[ ! $used =~ ^[0-9]+$ ]]; then
    echo "gpu_job: cannot read the card's memory use from nvidia-smi (got ${used:-nothing})" >&2
    exit 5
fi
if ! apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader); then
    echo "gpu_job: nvidia-smi could not list the compute processes" >&2
    exit 5
fi
if (( used > 256 )) || [[ -n $apps ]]; then
    echo "gpu_job: the card is in use: ${used} MiB used; compute processes: ${apps:-none}" >&2
    exit 5
fi
# Number of NVRM Xid lines in the kernel log since the epoch second $1; fails when the log cannot be read.
xids_since() {
    local log
    log=$(journalctl -k --no-pager --since "@$1") || return 1
    grep -c 'NVRM: Xid' <<< "$log" || [[ $? -eq 1 ]]
}
start_epoch=$(date +%s)
xids_since "$start_epoch" > /dev/null || { echo "gpu_job: journalctl -k cannot be read; the Xid check would be blind" >&2; exit 5; }
start=$SECONDS
"$tmo" --kill-after=30 "$timeout_s" "$@"
rc=$?
if ! n=$(xids_since "$start_epoch"); then
    echo "gpu_job: journalctl -k failed after the command; treating the card as suspect" >&2
    n=unreadable
fi
if [[ $n != 0 ]]; then
    mkdir -p "$env_dir"
    echo "$(date -Is) $n NVRM Xid line(s) during: $*" >> "$env_dir/GPU_STOP"
    echo "gpu_job: NVRM Xid lines (or an unreadable kernel log) after the job; wrote $env_dir/GPU_STOP" >&2
fi
echo "gpu_job: elapsed $((SECONDS - start)) s"
echo "rc=$rc"
exit "$rc"
