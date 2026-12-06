#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
vllm_exit=$(realpath -m -- "$2")
vllm_pid=$3
[[ "$vllm_pid" =~ ^[1-9][0-9]*$ ]]
cd -- "$stage"
test "$(cat primary-preflight.exit)" = 0
test "$(cat sglang/preflight.exit)" = 0
test "$(cat deepinfer/preflight.exit)" = 0

exec {guard}>same-host-follow.lock
flock -n "$guard"
test ! -e same-host-follow.exit

report_exit() {
    local path=$1 status=$2
    printf '%s\n' "$status" >"$path.next"
    mv -f -- "$path.next" "$path"
}

finish() {
    report_exit same-host-follow.exit "$?"
}
trap finish EXIT
trap 'exit 143' TERM

if [[ ! -s "$vllm_exit" ]]; then
    vllm_start=$(ps -p "$vllm_pid" -o lstart=)
    test -n "$vllm_start"
    while [[ ! -s "$vllm_exit" ]]; do
        live_start=$(ps -p "$vllm_pid" -o lstart= || true)
        if [[ "$live_start" != "$vllm_start" ]]; then
            [[ -s "$vllm_exit" ]] || exit 76
            break
        fi
        sleep 30
    done
fi
test "$(cat "$vllm_exit")" = 0

# Keep the independent reference arms on the same host. Each runner takes both device locks.
sglang_status=0
bash sglang/run_sglang_same_host_standby.sh stock "$stage/same-host-aisbench.lock" \
    >sglang/stock-formal.log 2>&1 || sglang_status=$?
report_exit sglang/stock-formal.exit "$sglang_status"

deepinfer_status=0
bash deepinfer/run_deepinfer_same_host_standby.sh \
    >deepinfer/stock-formal.log 2>&1 || deepinfer_status=$?
report_exit deepinfer/stock-formal.exit "$deepinfer_status"

((sglang_status == 0 && deepinfer_status == 0))
