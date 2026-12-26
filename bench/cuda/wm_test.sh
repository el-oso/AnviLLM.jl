#!/usr/bin/env bash
# wm_test.sh FILE_REGEX NAME_REGEX
# Runs the test items whose file name matches FILE_REGEX and whose name matches NAME_REGEX on
# the CUDA backend (an empty regex matches everything). Meant to run through gpu_job.sh.
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: wm_test.sh FILE_REGEX NAME_REGEX" >&2; exit 2; }
root="$HOME/Documents/claude"
export ANVILLM_TEST_BACKEND=cuda
export ANVILLM_TEST_FILE="$1"
export ANVILLM_TEST_ONLY="$2"
export ANVILLM_TEST_VERBOSE=1
cd "$root/AnviLLM.jl"
exec julia +1.13 --threads=4 --check-bounds=yes --project="$root/anvillm-cuda-env" test/runtests.jl
