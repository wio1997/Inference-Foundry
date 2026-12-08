#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
budget=$6
[[ "$stage" == "$root"/log/deepinfer-full-prefill-yield.* && ( "$budget" == 0 || "$budget" == 8192 ) ]]
cd -- "$stage"
exec {guard}>formal.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >formal.exit.next
    mv -- formal.exit.next formal.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet launch-inputs.sha256
quality=$(realpath -- "$(cat "$root/quality.run")")
[[ "$quality" == "$root"/deepinfer-pr285/single-run.* && -s "$quality/quality.json" ]]
[[ $(sha256sum "$quality/quality.json" | cut -d ' ' -f 1) == 56d313faab9ad1fdf3c982a1f2c01a9a46c66953c5cee7fc2bd9c6b0d01285c6 ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$quality/container.id")" 2>/dev/null || true) != true ]]
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

mkdir candidate
cp -a --reflink=auto "$root/candidate"/{packed-source,packed-overlay.sha256,attention_backend.py,attention_prefill_packed.py,probe_deepinfer_head32_quality.py,run_xllm_aisbench.py} candidate/
(cd candidate && sha256sum --check --strict --quiet packed-overlay.sha256)
python3 -B compose_packed_mixed_budget_launcher.py "$root/candidate/run_retained_formal.sh" candidate/run_deepinfer_pr285_single.sh
bash -n candidate/run_deepinfer_pr285_single.sh

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/candidate" TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0
export TASK18_DEEPINFER_MIXED_BUNDLE="$stage/bundle" TASK18_DEEPINFER_MIXED_BUDGET="$budget"
export TASK18_DEEPINFER_QUALITY_SOURCE="$quality"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_RETRY_PROFILES=131072 TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
unset TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_PREFILL_OVERLAY TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS
bash candidate/run_deepinfer_pr285_single.sh "$model" "$pool" formal
