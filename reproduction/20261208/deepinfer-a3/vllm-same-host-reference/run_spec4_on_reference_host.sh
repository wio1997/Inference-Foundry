#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
model=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
cd -- "$stage"
[[ $(cat preflight.exit) == 0 ]]
sha256sum --check --quiet SHA256SUMS
exec {guard}>reference.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >reference.exit.next
    mv reference.exit.next reference.exit
}
trap finish EXIT
trap 'exit 143' TERM
export TASK18_VLLM_SPEC4_ROOT="$stage" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
# The copied lease helper locates its recent-container check through local_tools.
export local_tools="$stage"
timeout --kill-after=60 21600 bash run_vllm_four_proposals.sh "$model" "$pool" "$stage/benchmark.lock"
