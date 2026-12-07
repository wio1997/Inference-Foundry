#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
runtime=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
trace_tools=$(realpath -- "$5")
overlay=$(realpath -- "$6")
dependency=$(realpath -- "$7")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$stage"
[[ "$stage" == "$root"/log/sglang-qli-geometry.decode-route.* ]]
[[ "$dependency" == "$root"/log/deepinfer-packed-coalescing.* ]]
[[ $(cat dry-run.exit) == 0 ]]
sha256sum --check --quiet SHA256SUMS

exec {guard}>"$root/log/sglang-decode-route-capture.lock"
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 21000))
pid=$(cat "$dependency/pair.pid")
[[ "$pid" =~ ^[0-9]+$ ]]
until [[ -s "$dependency/pair.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    if ! ps -p "$pid" -o pid= >/dev/null; then
        [[ -s "$dependency/pair.exit" ]] || exit 76
    fi
    sleep 60
done

export TASK18_SGLANG_TRACE_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_SGLANG_ROUTE_CAPTURE_OVERLAY="$overlay"
export TASK18_SGLANG_TRACE_DEVICE_WAIT_SECONDS=5400
unset TASK18_SGLANG_SHORT_DECODE_PROFILE TASK18_SGLANG_TRACE_DRY_RUN TASK18_SGLANG_PREFILL_PROFILE_STEP
unset TASK18_SGLANG_DP_SPEC_PREFILL_COORDINATION TASK18_SGLANG_QLI_VIRTUAL_OVERLAY
timeout --kill-after=50 16000 bash run_sglang_route_capture.sh "$runtime" "$pool" "$trace_tools" 32768 isolated
