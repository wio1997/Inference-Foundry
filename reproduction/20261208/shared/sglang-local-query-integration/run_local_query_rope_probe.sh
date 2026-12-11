#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
model=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
compat=$(realpath -e "$5")
cd "$job"
exec {guard}>rope.lock
flock -n "$guard"
[[ ! -e rope.exit ]]
name="task18-local-query-rope-${job##*.}"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517

finish() {
    local status=$?
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 20 "$name" >/dev/null 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >rope.exit.next
    mv -- rope.exit.next rope.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet --strict SHA256SUMS
[[ $(sha256sum "$model/quant_model_weights.safetensors.index.json" | cut -d' ' -f1) == c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2 ]]
sdk="$compat/runtime/g31/sdk/inplace_partial_rotary_mul.py"
bridge="$compat/runtime/g31/dsv41_rope_core5_g3.py"
extension="$compat/rope_build_core5_g1/lib/_sglang_v41_rope_core5_g3.cpython-312-aarch64-linux-gnu.so"
[[ $(sha256sum "$sdk" | cut -d' ' -f1) == 3e0dfda62066856b1808c6397c72503ad4c52136db7a0a77fcedc72413a4b3cd ]]
[[ $(sha256sum "$bridge" | cut -d' ' -f1) == 69f7b3a64e81fa9e290038132bfa3020d5a44f1e69a4be16a083e68eb8f123fb ]]
[[ $(sha256sum "$extension" | cut -d' ' -f1) == a7b61df31f0850a57380d3c8132171b568e9f7f08bbb9c57d6b7495ab16258a4 ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$job/npu-before.txt" 60 physical-device 0
timeout --kill-after=30 900 docker run --rm --runtime runc --network none --ipc host --privileged --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -e SGLANG_V41_ROPE_CORE5_EXTENSION=/rope-extension.so \
    -v "$sdk:/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/operators/rope/inplace_partial_rotary_mul.py:ro" \
    -v "$bridge:/task/dsv41_rope_core5_g3.py:ro" -v "$extension:/rope-extension.so:ro" \
    -v "$job:/task" -v "$model:/model:ro" --entrypoint /bin/bash "$image" -c '
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        export PYTHONPATH=/sgl-workspace/sglang/python:${PYTHONPATH:-}
        exec python3 -B /task/probe_local_query_rope.py /model "$@"
    ' local-query-rope "${@:6}" >rope.json.next 2>rope.stderr
mv -- rope.json.next rope.json
