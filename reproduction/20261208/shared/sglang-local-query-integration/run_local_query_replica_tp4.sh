#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
pool=$(realpath -e "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$3")
cd "$job"
exec {guard}>replica.lock
flock -n "$guard"
[[ ! -e replica.exit ]]
name="task18-local-query-replica-${job##*.}"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517

finish() {
    local result=$?
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 20 "$name" >/dev/null 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$result" >replica.exit.next
    mv -- replica.exit.next replica.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet --strict SHA256SUMS
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$job/npu-before.txt" 60 full
timeout --kill-after=20 180 docker run --rm --runtime runc --network host --ipc host --privileged --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" \
    --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$job:/task" \
    --entrypoint /bin/bash "$image" -c '
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        exec python3 -B -m torch.distributed.run --standalone --nproc-per-node=4 /task/probe_local_query_replica_tp4.py /task
    ' >replica.log 2>&1
for rank in 0 1 2 3; do
    test -s "replica-rank-$rank.json"
done
