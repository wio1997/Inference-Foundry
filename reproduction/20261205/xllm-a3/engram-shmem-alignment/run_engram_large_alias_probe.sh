#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$(realpath "$1")
pool=$(realpath "$2")
legacy=$(realpath "$3")
cd "$stage"
exec {guard}>run.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >run.exit.next; mv -- run.exit.next run.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet inputs.sha256

source "$stage/acquire_910c_node.sh"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
# The aliases are read through host DRAM, so require the common full-node lease.
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" npu-before.txt 3600
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
mkdir -m 700 ascend
for rows in 1048576 16777216; do
    status=0
    timeout --kill-after=15 600 docker run --rm --runtime ascend --security-opt seccomp=unconfined \
        --network none --cpus 4 --memory 12g --label task=TASK-18 --label "task18.run=${stage##*/}-$rows" \
        -e ASCEND_VISIBLE_DEVICES=2 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
        -e ASCEND_PROCESS_LOG_PATH=/test/ascend -e "ENGRAM_PROBE_ROWS=$rows" \
        -v "$stage:/test" -w /test --entrypoint /bin/bash "$image" -lc '
            set -e
            source /usr/local/Ascend/cann-9.2.0/set_env.sh
            exec python3 -B /test/probe_engram_shmem_alignment_npu.py --rows "$ENGRAM_PROBE_ROWS"
        ' >"rows-$rows.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"rows-$rows.exit"
    [[ "$status" == 0 ]] || exit "$status"
done
