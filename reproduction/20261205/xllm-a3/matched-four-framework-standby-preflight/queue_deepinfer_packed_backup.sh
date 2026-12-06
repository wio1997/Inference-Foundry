#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
stock=$(realpath -- "$6")
prior_sglang=$(realpath -- "$7")
[[ "$stage" == "$root"/log/deepinfer-packed-backup.* ]]
[[ "$stock" == "$root"/log/deepinfer-stock-quality.recovery.* ]]
[[ "$prior_sglang" == */log/sglang-qli-geometry.virtual-service.* ]]
cd -- "$stage"
sha256sum --check --quiet SHA256SUMS packed-overlay.sha256
test "$(cat "$root/log/deepinfer-runtime-preflight.exit")" = 0
exec {guard}>"$root/log/deepinfer-packed-backup.lock"
flock -n "$guard"

finish() {
  local status=$?
  printf '%s\n' "$status" >run.exit.next
  mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 54000))
wait_for_predecessor() {
  local terminal=$1 pid_file=$2 pid
  until [[ -s "$terminal" ]]; do
    (( SECONDS < deadline )) || return 75
    read -r pid <"$pid_file"
    [[ "$pid" =~ ^[0-9]+$ ]]
    if ! ps -p "$pid" -o pid= >/dev/null; then
      [[ -s "$terminal" ]] || return 76
      break
    fi
    sleep 45
  done
}
wait_for_predecessor "$stock/quality.exit" "$stock/quality.pid"
wait_for_predecessor "$prior_sglang/portable-service.exit" "$prior_sglang/portable-service.pid"

host=$(cat "$root/deepinfer-pr285/host-runtime-moe-layout-ready.txt")
printf '%s  %s\n' c004359ce87b873facb6d6c7e90f566c42cbc05668176546ceee5db4b6f4e8dd \
    "$host/source/deepinfer/model_executor/layers/attention_backend.py" | sha256sum --check --quiet
export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage" TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=10800
export TASK18_DEEPINFER_PHASE_SECONDS=1200 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
unset TASK18_DEEPINFER_RETRY_PROFILES TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_FORWARD_MODE_OVERLAY
unset TASK18_DEEPINFER_YOCO_KEEP_TOKENS TASK18_DEEPINFER_PREFILL_OVERLAY TASK18_DEEPINFER_ROUTING_OVERLAY
if [[ $(cat "$stock/quality.exit") == 0 ]]; then
  test -s "$stock/stock.json"
  install -m 600 -- "$stock/stock.json" "$stage/stock-quality.json"
fi
TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=1 timeout --kill-after=50 20500 bash ./run_deepinfer_pr285_single.sh "$model" "$pool" quality
quality=$(cat "$root/log/active-deepinfer-pr285-quality.txt")
[[ "$quality" == "$root/deepinfer-pr285/single-run."* && -s "$quality/quality.json" ]]
install -m 600 -- "$quality/quality.json" packed-quality.json
printf '%s\n' "$quality" >quality.path
TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768 \
    timeout --kill-after=50 20500 bash ./run_deepinfer_pr285_single.sh "$model" "$pool" formal
formal=$(cat "$root/log/active-deepinfer-pr285-single.txt")
[[ "$formal" == "$root/deepinfer-pr285/single-run."* && -s "$formal/aisbench/formal_32768_validated.json" ]]
printf '%s\n' "$formal" >formal.path
