#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
formal=$(realpath -- "$3")
pool=$(realpath -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$5")
physical=${6:?Physical Ascend card required}
probe_args=("${@:7}")
[[ "$stage" == "$root/log/"* && "$formal" == "$root/log/"* && "$physical" =~ ^[0-7]$ ]]
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
work="$root/deepinfer-pr285"
source_tree="$root/candidate/packed-source"
provider=$(cat "$root/log/active-deepinfer-pr285-provider-binding-build.txt")
flashmla=$(cat "$work/flashmla-runtime-ready.txt")
python_deps=$(cat "$work/python-deps-ready.txt")
[[ "$provider" == "$work/operator-build."* && "$flashmla" == "$work/flashmla-runtime."* ]]
[[ "$python_deps" == "$work/python-deps."* && -s "$source_tree/deploy/ascend_910c/performance.env" ]]
[[ $(sha256sum "$root/candidate/packed-overlay.sha256" | cut -d ' ' -f 1) == 073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285 ]]
[[ $(sha256sum "$source_tree/deepinfer/ascend_910c/ops/attention_prefill_packed.py" | cut -d ' ' -f 1) == 5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2 ]]
[[ $(sha256sum "$source_tree/deepinfer/model_executor/layers/attention_backend.py" | cut -d ' ' -f 1) == ce46d7e7819fbf620716167adde5c9224e01277899d03f1f60dc880879d08d4b ]]
(
    cd "$provider/vllm_ascend"
    printf '%s\n' \
        '78b181aceeab6cc58034fd4b94f00f24bbf33d3a738a732b0352b0d06ab408ee  _cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so' \
        '4c441796b746ca0bb762c5ce8dcb6b6006f82021971f064b832862fe613f2465  vllm_ascend_C.cpython-312-aarch64-linux-gnu.so' |
        sha256sum --check --strict --quiet
)

printf 'waiting-formal-service\n' >probe.phase
deadline=$((SECONDS + 10800))
pid=$(cat "$formal/formal.pid")
until [[ -s "$formal/formal.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 25
done
printf 'claiming-diagnostic-card\n' >probe.phase
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/npu-before.txt" 1200 physical-device "$physical"
logical=$((2 * physical))
printf '%s %s\n' "$physical" "$logical" >device-selection.txt

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf 'checking-packed-ca-prefill\n' >probe.phase
timeout --kill-after=20 900 docker run --rm --runtime ascend --network none --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label "task18.run=${stage##*/}" -e "ASCEND_VISIBLE_DEVICES=$logical" \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e DEEPINFER_TASK18_PACKED_PREFILL=1 \
    -e PYTHONPATH=/provider:/deepinfer-source:/flashmla:/python-deps \
    -e TRITON_CACHE_DIR=/probe/triton -e ASCEND_PROCESS_LOG_PATH=/probe/ascend \
    -v "$stage:/probe" -v "$provider:/provider:ro" -v "$source_tree:/deepinfer-source:ro" \
    -v "$flashmla:/flashmla:ro" -v "$python_deps:/python-deps:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.1/set_env.sh
        source /deepinfer-source/deploy/ascend_910c/performance.env
        vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        torch_npu_lib=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec(\"torch_npu\").origin).parent / \"lib\")")
        export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        export LD_LIBRARY_PATH="$vendor/op_api/lib:$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        mkdir -p /probe/triton /probe/ascend
        exec python3 -Bu /probe/probe_physical_ca_prefill.py "$@"
    ' probe "${probe_args[@]}" >probe.jsonl 2>probe.log
