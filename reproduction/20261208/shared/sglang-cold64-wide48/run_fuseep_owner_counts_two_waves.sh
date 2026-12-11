#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e "$1")
pool=$(realpath -e "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$3")
physical=$4
[[ "$physical" =~ ^[0-7]$ ]]
device=$((physical*2))
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -e probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum -c --strict --quiet SHA256SUMS
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect -f '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$job/npu-before.txt" 120 physical-device "$physical"
name="task18-owner-two-waves-${job##*.}"
printf '%s\n' "$name" >container.name
mkdir -p triton tmp
timeout --kill-after=20 420 docker run --rm --name "$name" --runtime runc --network none --ipc host --privileged \
    --device "/dev/davinci$device" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    --label task=TASK-18 --label "task18.run=$name" \
    -e "ASCEND_RT_VISIBLE_DEVICES=$device" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TMPDIR=/probe/tmp -e TRITON_CACHE_DIR=/probe/triton \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$job:/probe" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
        exec python3 -B /probe/probe_fuseep_owner_counts_two_waves.py /probe/receipts.json
    ' >device.log 2>&1
test -s receipts.json
