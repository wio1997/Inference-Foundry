#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
baseline=$(realpath -- "$6")
predecessor=$(realpath -- "$7")
[[ "$stage" == "$root/log/deepinfer-inflight-routing."* ]]
[[ "$baseline" == "$root/deepinfer-pr285/single-run."* ]]
[[ "$predecessor" == "$root/log/deepinfer-packed-service."* ]]
cd -- "$stage"
sha256sum --check --quiet SHA256SUMS
exec {guard_fd}>"$root/log/deepinfer-inflight-routing.lock"
flock -n "$guard_fd"

finish() {
    local code=$?
    printf '%s\n' "$code" >route.exit.next
    mv -f -- route.exit.next route.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 54000))
until [[ -s "$predecessor/run.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    read -r predecessor_pid <"$predecessor/run.pid"
    [[ "$predecessor_pid" =~ ^[0-9]+$ ]] || exit 76
    if ! ps -p "$predecessor_pid" -o pid= >/dev/null; then
        [[ -s "$predecessor/run.exit" ]] || exit 76
        break
    fi
    sleep 45
done

read -r utilization <"$baseline/gpu-memory-utilization.txt"
printf '%s  %s\n' 1e77da980998fdc6e0817541115d161024e3263d8ce3b8df013a216f63edef1a \
    "$baseline/aisbench/formal_32768_validated.json" | sha256sum --check --quiet
unset TASK18_DEEPINFER_PACKED_PREFILL_DIR TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS
export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION="$utilization"
export TASK18_DEEPINFER_PREFILL_OVERLAY="$stage/attention_prefill.py"
export TASK18_DEEPINFER_ROUTING_OVERLAY="$stage/task18_deepinfer_pr285.py"
export TASK18_DEEPINFER_RETRY_PROFILES=32768 TASK18_DEEPINFER_SEED_RUN="$baseline"
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=10800 TASK18_DEEPINFER_PHASE_SECONDS=5400

timeout --kill-after=50 28000 bash ./run_deepinfer_pr285_single.sh "$model" "$pool" formal
candidate=$(cat "$root/log/active-deepinfer-pr285-inflight-routing.txt")
[[ "$candidate" == "$root/deepinfer-pr285/single-run."* && -s "$candidate/aisbench/formal_32768_validated.json" ]]
printf '%s\n' "$candidate" >formal.path
