#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$3")
physical=$4
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >probe.exit.next; mv -- probe.exit.next probe.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet fixture.sha256
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/npu-before.txt" 600 physical-device "$physical"
logical=$((2 * physical))
printf '%s %s\n' "$physical" "$logical" >selection.txt
mkdir -p ascend-device triton

timeout --kill-after=15 480 docker run --rm --runtime ascend --network none --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label task18.run=fuseep-owner-counts \
    -e "ASCEND_VISIBLE_DEVICES=$logical" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_PROCESS_LOG_PATH=/probe/ascend-device \
    -e TRITON_CACHE_DIR=/probe/triton -v "$stage:/probe" --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        cd /probe
        exec python3 -Bu probe_fuseep_owner_counts.py
    ' >probe.jsonl 2>probe.log
