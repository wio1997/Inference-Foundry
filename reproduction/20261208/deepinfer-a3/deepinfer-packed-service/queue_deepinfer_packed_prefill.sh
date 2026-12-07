#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -- "$1")
stage=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
prior=$6
base=$(realpath -- "$7")
cd "$root"
[[ "$stage" == "$root/log/deepinfer-packed-service."* && -d "$pool" && -d "$legacy" ]]
[[ "$prior" == "$root/log/sglang-qli-geometry.virtual-service."*"/run.exit" ]]
[[ "$base" == "$root/deepinfer-pr285/single-run."* && -s "$base/aisbench/formal_32768_validated.json" ]]
(cd "$stage" && sha256sum --check --quiet SHA256SUMS packed-overlay.sha256)
exec 9>"$root/log/deepinfer-packed-service.lock"
flock -n 9
finish() {
    local status=$?
    printf '%s\n' "$status" >"$stage/run.exit.next"
    mv -f "$stage/run.exit.next" "$stage/run.exit"
}
trap finish EXIT
trap 'exit 143' TERM
host=$(cat "$root/deepinfer-pr285/host-runtime-moe-layout-ready.txt")
printf '%s  %s\n' c004359ce87b873facb6d6c7e90f566c42cbc05668176546ceee5db4b6f4e8dd "$host/source/deepinfer/model_executor/layers/attention_backend.py" | sha256sum --check --quiet
printf '0\n' >"$stage/preflight.exit"

deadline=$((SECONDS + 54000))
until [[ -s "$prior" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 45
done
export TASK18_DEEPINFER_TASK_ROOT="$root"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage"
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=10800 TASK18_DEEPINFER_PHASE_SECONDS=1200
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION
read -r TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION <"$base/gpu-memory-utilization.txt"
unset TASK18_DEEPINFER_RETRY_PROFILES TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS TASK18_DEEPINFER_PREFILL_OVERLAY
TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=1 timeout --kill-after=50 15300 bash "$stage/run_deepinfer_pr285_single.sh" "$model" "$pool" quality
quality_run=$(cat "$root/log/active-deepinfer-pr285-quality.txt")
[[ "$quality_run" == "$root/deepinfer-pr285/single-run."* && -s "$quality_run/quality.json" ]]
install -m 600 "$quality_run/quality.json" "$stage/packed-quality.json"
printf '%s\n' "$quality_run" >"$stage/quality.path"
grep -E 'DEEPINFER_PACKED_PREFILL rows=[0-9]+ packed=[0-9]+' "$quality_run/docker-final.log" >"$stage/quality-packed-rows.log" || true
TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768 timeout --kill-after=50 15300 bash "$stage/run_deepinfer_pr285_single.sh" "$model" "$pool" formal
formal_run=$(cat "$root/log/active-deepinfer-pr285-single.txt")
[[ "$formal_run" == "$root/deepinfer-pr285/single-run."* && -s "$formal_run/aisbench/formal_32768_validated.json" ]]
printf '%s\n' "$formal_run" >"$stage/formal.path"
