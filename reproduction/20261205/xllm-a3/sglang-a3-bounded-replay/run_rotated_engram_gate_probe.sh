#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$3")
physical=$4
rotation=$(realpath -- "$5")
mode=()
if [[ ${6:-} == epilogue ]]; then
    mode=(--epilogue-only)
fi
[[ "$physical" =~ ^[0-7]$ ]]
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local rc=$?
    printf '%s\n' "$rc" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --strict --check --quiet inputs.sha256
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf 'waiting-for-one-physical-device\n' >probe.phase
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/npu-before.txt" 600 physical-device "$physical"
logical=$((2 * physical))
printf '%s %s\n' "$physical" "$logical" >device-selection.txt
mkdir -p ascend cache
printf 'running-rotated-engram-gate-on-one-logical-device\n' >probe.phase
timeout --kill-after=20 900 docker run --rm --runtime ascend --network none --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label "task18.run=${stage##*/}" -e "ASCEND_VISIBLE_DEVICES=$logical" \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e TRITON_CACHE_DIR=/probe/cache -e ASCEND_PROCESS_LOG_PATH=/probe/ascend \
    -v "$stage:/probe" -v "$rotation:/rotation/quarot.safetensors:ro" --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        cd /probe
        exec python3 -Bu probe_sglang_rotated_engram_gate.py engram_npu_uva.py \
            candidate/engram_npu_uva.py candidate/engram_gate_a3.py /rotation/quarot.safetensors "$@"
    ' probe "${mode[@]}" >probe.stdout 2>probe.stderr
printf 'rotated-engram-gate-probe-complete\n' >probe.phase
