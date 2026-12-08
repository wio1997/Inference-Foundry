#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
parent=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$6")
[[ "$stage" == "$root/log/"* && "$parent" == "$root/deepinfer-pr285/single-run."* ]]
cd "$stage"
exec {guard}>formal.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >formal.exit.next
    mv -- formal.exit.next formal.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$parent/container.id")" 2>/dev/null || true) != true ]]
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
printf 'rendering-physical-ca-runtime\n' >formal.phase
python3 -B prepare_physical_ca_model.py "$root/candidate" "$stage/candidate"
bash -n "$stage/candidate/run_physical_ca_formal.sh"

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/candidate"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$parent"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200
export TASK18_DEEPINFER_RETRY_PROFILES=131072 TASK18_DEEPINFER_PHASE_SECONDS=1800
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-cold128-physical-ca\n' >formal.phase
bash "$stage/candidate/run_physical_ca_formal.sh" "$model" "$pool" formal >candidate.log 2>&1
