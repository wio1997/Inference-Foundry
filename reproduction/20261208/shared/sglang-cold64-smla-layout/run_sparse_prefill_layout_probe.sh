#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
vendor=$(realpath -e "$2")
extension=$(realpath -e "$3")
pool=$(realpath -e "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$5")
cd "$job"
exec {guard}>layout.lock
flock -n "$guard"
[[ ! -e layout.exit ]]
name="task18-smla-prefill-layout-${job##*.}"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517

finish() {
    local status=$?
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 20 "$name" >/dev/null 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >layout.exit.next
    mv -- layout.exit.next layout.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet --strict SHA256SUMS
[[ $(sha256sum "$vendor/op_api/lib/libsglang_v41_a3_opapi.so" | cut -d' ' -f1) == 327bf0843aecc1cdea1633ac2131fcdd5ad9fe7e7a06bd7f985fbe1bcfd1d74a ]]
[[ $(sha256sum "$extension" | cut -d' ' -f1) == 601ae0f13cc8f9326d0ac8c450d72cfdbc48d6b1074b28a4c61f101d46120b32 ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$job/npu-before.txt" 60 physical-device 0
timeout --kill-after=30 900 docker run --rm --runtime runc --network none --ipc host --privileged --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$job:/task" -v "$vendor:/task-vendor:ro" -v "$extension:/task-extension.so:ro" \
    --entrypoint /bin/bash "$image" -c '
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        export ASCEND_CUSTOM_OPP_PATH=/task-vendor:${ASCEND_CUSTOM_OPP_PATH:-}
        export SGLANG_V41_A3_OPAPI_LIBRARY=/task-vendor/op_api/lib/libsglang_v41_a3_opapi.so
        exec python3 -B /task/probe_sparse_prefill_layout.py /task-extension.so "$@"
    ' sparse-layout "${@:6}" >layout.json.next 2>layout.stderr
mv -- layout.json.next layout.json
