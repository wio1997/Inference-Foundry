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
exec {guard}>pipeline.lock
flock -n "$guard"
[[ ! -e pipeline.exit ]]
name="task18-prefill-width-${job##*.}"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517

finish() {
    local status=$?
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 20 "$name" >/dev/null 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >pipeline.exit.next
    mv -- pipeline.exit.next pipeline.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet --strict SHA256SUMS
[[ $(sha256sum "$vendor/op_api/lib/libsglang_v41_a3_opapi.so" | cut -d' ' -f1) == 327bf0843aecc1cdea1633ac2131fcdd5ad9fe7e7a06bd7f985fbe1bcfd1d74a ]]
[[ $(sha256sum "$extension" | cut -d' ' -f1) == 601ae0f13cc8f9326d0ac8c450d72cfdbc48d6b1074b28a4c61f101d46120b32 ]]
source ./acquire_width_probe_pair.sh
program=probe_compact_prefill_width.py
model=$(realpath -e "$TASK18_WQB_PROBE_MODEL")
[[ $(sha256sum "$model/quant_model_weights.safetensors.index.json" | cut -d' ' -f1) == c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2 ]]
compat=${vendor%/*}
sdk="$compat/runtime/g31/sdk/inplace_partial_rotary_mul.py"
bridge="$compat/runtime/g31/dsv41_rope_core5_g3.py"
rope="$compat/rope_build_core5_g1/lib/_sglang_v41_rope_core5_g3.cpython-312-aarch64-linux-gnu.so"
[[ $(sha256sum "$sdk" | cut -d' ' -f1) == 3e0dfda62066856b1808c6397c72503ad4c52136db7a0a77fcedc72413a4b3cd ]]
[[ $(sha256sum "$bridge" | cut -d' ' -f1) == 69f7b3a64e81fa9e290038132bfa3020d5a44f1e69a4be16a083e68eb8f123fb ]]
[[ $(sha256sum "$rope" | cut -d' ' -f1) == a7b61df31f0850a57380d3c8132171b568e9f7f08bbb9c57d6b7495ab16258a4 ]]
first_physical=${TASK18_WIDTH_PROBE_FIRST_PHYSICAL:?Specify the first physical NPU}
acquire_910c_node "$pool" "$job/npu-before.txt" 60 two-physical-devices "$first_physical"
devices=()
visible=()
for ((id = first_physical * 2; id < first_physical * 2 + 4; id++)); do
    devices+=(--device "/dev/davinci$id")
    visible+=("$id")
done
visibility=$(IFS=,; printf '%s' "${visible[*]}")
timeout --kill-after=30 900 docker run --rm --runtime runc --network host --ipc host --privileged --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" \
    "${devices[@]}" \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e "ASCEND_RT_VISIBLE_DEVICES=$visibility" -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$job:/task" -v "$vendor:/task-vendor:ro" -v "$extension:/task-extension.so:ro" -v "$model:/model:ro" \
    -v "$sdk:/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/operators/rope/inplace_partial_rotary_mul.py:ro" \
    -v "$bridge:/task/dsv41_rope_core5_g3.py:ro" -v "$rope:/rope-extension.so:ro" \
    -e SGLANG_V41_ROPE_CORE5_EXTENSION=/rope-extension.so \
    --entrypoint /bin/bash "$image" -c '
        program=$1
        shift
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        export ASCEND_CUSTOM_OPP_PATH=/task-vendor:${ASCEND_CUSTOM_OPP_PATH:-}
        export SGLANG_V41_A3_OPAPI_LIBRARY=/task-vendor/op_api/lib/libsglang_v41_a3_opapi.so
        export PYTHONPATH=/sgl-workspace/sglang/python:${PYTHONPATH:-}
        exec python3 -B -m torch.distributed.run --standalone --nproc-per-node=4 \
            "/task/$program" /task-extension.so /task "$@"
    ' sparse-pipeline "$program" "${@:6}" >pipeline.log 2>&1
for rank in 0 1 2 3; do
    test -s "rank-$rank.json"
done
