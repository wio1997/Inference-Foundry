#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
model=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
cd "$job"
exec {guard}>projection.lock
flock -n "$guard"
[[ ! -e projection.exit ]]
name="task18-prefill-wqb-local-rows-${job##*.}"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517

finish() {
    local status=$?
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 20 "$name" >/dev/null 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >projection.exit.next
    mv -- projection.exit.next projection.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet --strict SHA256SUMS
[[ $(sha256sum "$model/quant_model_weights.safetensors.index.json" | cut -d' ' -f1) == c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2 ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$job/npu-before.txt" 60 physical-device 0
timeout --kill-after=30 900 docker run --rm --runtime runc --network none --ipc host --privileged --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$job:/task" -v "$model:/model:ro" --entrypoint /bin/bash "$image" -c '
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        exec python3 -B /task/probe_prefill_wqb_local_rows.py /model "$@"
    ' wqb-local-rows "${@:5}" >projection.json.next 2>projection.stderr
mv -- projection.json.next projection.json
