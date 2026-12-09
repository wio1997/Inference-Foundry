#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e -- "$1")
stage=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
cd -- "$work"
exec {guard}>vllm-bootstrap.lock
flock -n "$guard"
finish() {
    local result=$?
    printf '%s\n' "$result" >vllm-reference.exit.next
    mv -f -- vllm-reference.exit.next vllm-reference.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-current-image-transfer\n' >vllm-reference.phase
pid=$(cat "$work/pull.pid")
deadline=$((SECONDS + 7200))
until [[ -s "$work/pull.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$work/pull.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done

[[ "$(cat "$stage/preflight.exit")" == 0 ]]
(cd "$stage" && sha256sum --check --strict --quiet SHA256SUMS)
test -s "$work/vllm-rebound-runtime-verified.json"
printf 'acquiring-lease-for-four-tier-reference\n' >vllm-reference.phase
export TASK18_VLLM_SPEC4_ROOT="$stage" TASK18_LEGACY_NPU_LOCK_DIR=""
export TASK18_VLLM_SPEC4_PROFILES="32768 65536 131072 262144"
export TASK18_MAX_IDLE_HBM_MIB=16384 local_tools="$stage"
touch "$stage/benchmark.lock"
timeout --kill-after=60 21600 bash "$stage/run_vllm_four_proposals.sh" \
    "$model" "$pool" "$stage/benchmark.lock"
printf 'four-tier-reference-completed\n' >vllm-reference.phase
