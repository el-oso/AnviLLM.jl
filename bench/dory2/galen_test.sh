#!/usr/bin/env bash
# galen_test.sh FILE_REGEX NAME_REGEX TIMEOUT_S LOG
# Runs the test items whose file and name match the regexes (Pkg.test, filtered by ANVILLM_TEST_FILE and
# ANVILLM_TEST_ONLY) on galen's GPU through gpu_safe.sh, passing ANVILLM_TEST_VERBOSE (1: per-item wall times) through.
# Submit it as an xcjob GPU job: xcjob submit -m 20 -t 12.
set -euo pipefail
[[ $# -eq 4 ]] || { echo "usage: galen_test.sh FILE_REGEX NAME_REGEX TIMEOUT_S LOG" >&2; exit 2; }
export ANVILLM_TEST_FILE=$1 ANVILLM_TEST_ONLY=$2
export ANVILLM_TEST_BACKEND=${ANVILLM_TEST_BACKEND:-amdgpu}
export ANVILLM_TEST_VERBOSE=${ANVILLM_TEST_VERBOSE:-}
export PASSENV="ANVILLM_TEST_BACKEND ANVILLM_TEST_FILE ANVILLM_TEST_ONLY ANVILLM_TEST_VERBOSE"
cd "$(dirname "$0")/../.."
rc=0
"$HOME/Documents/claude/anvillm-scratch/gpu_safe.sh" "$4" timeout -k 30 "$3" \
    julia +1.13 --project=. -e 'using Pkg; Pkg.test()' || rc=$?
echo rc=$rc; exit $rc
