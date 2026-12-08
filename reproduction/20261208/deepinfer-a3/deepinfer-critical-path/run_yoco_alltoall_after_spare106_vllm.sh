#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
preceding=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
cd -- "$root"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet peer-inputs.sha256
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
pid=$(cat "$preceding/sequence.pid")
deadline=$((SECONDS + 26000))
printf 'waiting-same-host-vllm-four-tiers\n' >queue.phase
until [[ -s "$preceding/sequence.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
if [[ $(cat "$preceding/sequence.exit") != 0 ]]; then
    printf 'classify-predecessor-container-exit-before-device-reuse\n' >queue.phase
    exit 76
fi

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$root/candidate"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$root/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES='32768 65536 131072 262144' TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-same-host-deepinfer-yoco-alltoall\n' >queue.phase
bash candidate/run_yoco140_alltoall_remaining.sh "$model" "$pool" formal
