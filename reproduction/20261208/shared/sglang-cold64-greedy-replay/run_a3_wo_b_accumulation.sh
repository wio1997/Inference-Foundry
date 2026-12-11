#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
model=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
settings=()
probe=()
runtime=(--runtime ascend)
case "${5:-}" in
    "") ;;
    verify-widths) probe=(--rows 5 10 15) ;;
    draft-widths) probe=(--rows 4 8 12 16 --weight mtp.0.attn.wo_b.weight) ;;
    draft-widths-explicit)
        probe=(--rows 4 8 12 16 --weight "${6:-mtp.0.attn.wo_b.weight}")
        runtime=(--privileged --cap-add IPC_LOCK --ipc host -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro)
        for device in /dev/davinci{0..15} /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
            [[ -c "$device" ]]
            runtime+=(--device "$device")
        done
        ;;
    true) settings=(-e HCCL_DETERMINISTIC=true) ;;
    aicpu-group) probe=(--aicpu-group) ;;
    aicpu-group-64) probe=(--aicpu-group --aicpu-buffer-mib 64) ;;
    aicpu-verify-graph) probe=(--aicpu-group --aicpu-buffer-mib 64 --target-verify-graph) ;;
    *) exit 64 ;;
esac
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

source ./acquire_910c_node.sh
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$job/npu-before.txt" 30
[[ -z $(ss -Hl 'sport = :29597') ]]
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
output="$job/results"
mkdir -p "$output/ascend"
leaf=${job##*/}
name="task18-a3-wo-b-collectives-${leaf##*.}"
printf '%s\n' "$name" >container.name
printf 'running-wo-b-collectives\n' >run.phase
status=0
timeout --kill-after=30 550 docker run --rm "${runtime[@]}" --network host --name "$name" \
    --cpus=24 --memory=64g --ulimit core=0:0 --label task=TASK-18 --label "task18.run=$name" \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_IF_BASE_PORT=62004 \
    -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
    "${settings[@]}" \
    -v "$model:/model:ro" -v "$job:/probe:ro" -v "$output:/output" --entrypoint python3 "$image" \
    -B /probe/clone3_compat_exec.py python3 -Bu /probe/run_compact_probe_ranks.py \
    /probe/probe_a3_wo_b_accumulation.py /model /output "${probe[@]}" >"$job/device.log" 2>&1 || status=$?
if [[ $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null || true) == true ]]; then
    docker wait "$name" >"$job/container.wait" || true
fi
(( status == 0 )) || exit "$status"
[[ $(find "$output" -maxdepth 1 -name 'rank-??.json' -type f | wc -l) == 16 ]]
printf 'wo-b-collectives-complete\n' >run.phase
