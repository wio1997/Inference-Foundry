#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
pool=$(realpath -e -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$3")
coordination=$(realpath -e -- "$4")
candidate_rows=${5:-256}
[[ "$candidate_rows" == 256 || "$candidate_rows" == 512 ]]
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM
printf '%s  engram_npu_uva.py\n' e1d1a3ede48fd3e476c361aa2a8618a26fa6119161a7bf82697623d63d5968cf | sha256sum -c
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source "$coordination"
printf 'waiting-for-one-physical-device\n' >probe.phase
acquire_910c_node "$pool" "$job/npu-before.txt" 300 physical-device 0
mkdir ascend
printf 'running-dp2-engram-chunk-probe\n' >probe.phase
timeout --kill-after=20 420 docker run --rm --runtime ascend --network none --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label "task18.run=${job##*/}" -e ASCEND_VISIBLE_DEVICES=0 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e ASCEND_PROCESS_LOG_PATH=/probe/ascend \
    -v "$job:/probe" --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        cd /probe
        exec python3 -Bu probe_dp2_engram_chunk.py --candidate-rows "$1"
    ' probe "$candidate_rows" >probe.stdout 2>probe.stderr
printf 'dp2-engram-chunk-probe-complete\n' >probe.phase
