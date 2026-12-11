#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
model=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
cd "$job"
exec {guard}>layout-probe.lock
flock -n "$guard"
[[ ! -e layout-probe.exit ]]
name="task18-prefill-projection-layout-${job##*.}"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517

finish() {
    local status=$?
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 20 "$name" >/dev/null 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >layout-probe.exit.next
    mv -- layout-probe.exit.next layout-probe.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet --strict SHA256SUMS
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$job/npu-before.txt" 60 physical-device 0
timeout --kill-after=30 900 docker run --rm --runtime runc --network none --ipc host --privileged --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$job:/task" -v "$model:/model:ro" --entrypoint /bin/bash "$image" -c '
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        exec python3 -B /task/probe_prefill_bf16_projection_layout.py /model
    ' >layout-probe.json.next 2>layout-probe.stderr
mv -- layout-probe.json.next layout-probe.json
