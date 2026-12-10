#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
provider=$(realpath -e "$2")
reference=$(realpath -e "$3")
pool=$(realpath -e "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$5")
cd "$job"
exec {guard}>grouped.lock
flock -n "$guard"
[[ ! -e grouped.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >grouped.exit.next
    mv -- grouped.exit.next grouped.exit
}
trap finish EXIT
trap 'exit 143' TERM

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect -f '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
binding=("$provider/vllm_ascend/"vllm_ascend_C*.so)
vendor="$provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
[[ ${#binding[@]} == 1 ]]
printf '%s  %s\n' \
    4c441796b746ca0bb762c5ce8dcb6b6006f82021971f064b832862fe613f2465 "${binding[0]}" \
    78b181aceeab6cc58034fd4b94f00f24bbf33d3a738a732b0352b0d06ab408ee "$vendor/op_api/lib/libcust_opapi.so" \
    2e9f9103e15c9d9b53b34af097dd727a8a8327acfb7add0b7677cb7edb1d5e18 "$reference/fixture.pt" \
    | sha256sum --check --strict --quiet
[[ $(cat "$reference/pair.exit") == 0 ]]
sha256sum --check --strict --quiet SHA256SUMS

source "$reference/acquire_910c_node.sh"
printf 'acquiring-primary-for-deepinfer-grouped\n' >grouped.phase
TASK18_MAX_IDLE_HBM_MIB=4096 acquire_910c_node "$pool" "$job/npu-before.txt" 120
printf 'running-deepinfer-grouped-comparison\n' >grouped.phase
name="task18-c256-deepinfer-grouped-${job##*.}"
status=0
timeout --kill-after=20 300 docker run --rm --privileged --network none --cpus 4 --memory 12g \
    --name "$name" --label task=TASK-18 --label "task18.run=$name" \
    -e ASCEND_RT_VISIBLE_DEVICES=2 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e VLLM_BATCH_INVARIANT=0 -e DEEPINFER_TASK18_QLI_GROUPING=on \
    -v "$job:/proof" -v "$provider:/provider:ro" -v "$reference:/reference:ro" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann-9.2.1/set_env.sh
        vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        torch_npu_lib=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec(\"torch_npu\").origin).parent / \"lib\")")
        export PYTHONPATH=/provider:/reference${PYTHONPATH:+:$PYTHONPATH}
        export LD_LIBRARY_PATH="$vendor/op_api/lib:$torch_npu_lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        exec python3 -B /proof/check_grouped_prefill_qli.py --fixture /reference/fixture.pt --output /proof/deepinfer-qli-grouped.json
    ' >grouped-container.log 2>&1 || status=$?
if docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
    docker wait "$name" >grouped.container.wait || true
fi
npu-smi info >npu-after.txt
task18_910c_node_idle npu-after.txt
((status == 0)) || exit "$status"
test -s deepinfer-qli-grouped.json
printf 'deepinfer-grouped-probe-verified\n' >grouped.phase
