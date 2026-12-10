#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
predecessor=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -e probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

printf 'waiting-for-previous-npu-work\n' >probe.phase
previous_pid=$(cat "$predecessor/probe.pid")
deadline=$((SECONDS + 2400))
until [[ -s "$predecessor/probe.exit" ]]; do
    ps -p "$previous_pid" -o args= | grep -Fq "$predecessor/" || [[ -s "$predecessor/probe.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done

source ./acquire_910c_node.sh
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$job/npu-before.txt" 900
[[ -z $(ss -Hl 'sport = :29597') ]]
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
name="task18-compact-weight-exchange-${job##*.}"
mkdir -p results/ascend
printf '%s\n' "$name" >container.name
printf 'running-weight-exchange\n' >probe.phase
status=0
timeout --kill-after=30 600 docker run --rm --runtime ascend --network host --name "$name" \
    --cpus=24 --memory=64g --ulimit core=0:0 --label task=TASK-18 --label "task18.run=$name" \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_IF_BASE_PORT=62004 \
    -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
    -v "$job:/probe:ro" -v "$job/results:/output" --entrypoint python3 "$image" \
    -B /probe/clone3_compat_exec.py python3 -Bu /probe/run_compact_probe_ranks.py \
    /probe/probe_compact_weight_exchange_ep16.py /probe/compact-weight-view-fixture.json /output \
    >weight-exchange.log 2>&1 || status=$?
if [[ $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null || true) == true ]]; then
    docker wait "$name" >container.wait || true
fi
(( status == 0 )) || exit "$status"
[[ $(find results -maxdepth 1 -name 'rank-??.json' -type f | wc -l) == 16 ]]
printf 'all-weight-exchanges-verified\n' >probe.phase
