#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
reference=$(realpath -- "$2")
pool=$(realpath -- "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$4")
runtime="$reference/runtime"
provider=continuation_G58_provider_isolation_20261115/provider4/custom_transformer/op_api/lib/libcust_opapi.so
binding=continuation_G57_binding_isolation_20261115/build/sglang_dsv41_fused_hidden.so
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
cd -- "$job"

exec {job_lock}>probe.lock
flock -n "$job_lock"
container_id=
finish() {
    local code=$?
    if [[ -n "$container_id" ]]; then
        docker logs "$container_id" >probe-container.log 2>&1 || true
        if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}}' "$container_id" 2>/dev/null || true) == "${job##*/}" ]]; then
            if [[ $(docker inspect --format '{{.State.Running}}' "$container_id") == true ]]; then
                docker stop --time 10 "$container_id" >/dev/null || true
            fi
            docker rm "$container_id" >/dev/null || true
        fi
        npu-smi info >npu-after.txt || true
    fi
    printf '%s\n' "$code" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf '%s\n' \
    "0dbe1b17166ebd4a6fd8ab483467654a06ea56b88a497e354723a71add1ad33d  fuseep_2560_probe.py" \
    "5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea  $runtime/$provider" \
    "c770f93b60054c0f10313f158a51f4e807c84a8ad39f78cbbfb9e16fa029db18  $runtime/$binding" \
    "3dddbdd696b902207577aec1c12390d9b1bda1fccbb5e8194677e90edd85b3a6  $reference/acquire_910c_node.sh" \
    | sha256sum --check --strict
[[ $(docker image inspect "$image" --format '{{.Architecture}}') == arm64 ]]
source "$reference/acquire_910c_node.sh"
printf 'waiting-for-idle-lease\n' >probe.phase
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$job/npu-before.txt" 30
[[ -z $(ss -Hl 'sport = :62064') ]]
[[ -z $(ss -Hl 'sport = :18766') ]]
mkdir results ascend-logs
devices=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
for i in {0..15}; do
    devices+=(--device "/dev/davinci$i")
done
container_id=$(docker run -d --name "task18-fuseep-2560-${job##*.}" \
    --label task=TASK-18 --label "task18.run=${job##*/}" \
    --privileged "${devices[@]}" --network host --ipc private --shm-size 64g \
    --ulimit memlock=-1 --cap-add IPC_LOCK \
    -v "$runtime:/task:ro" -v "$job:/probe" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_IF_BASE_PORT=62064 \
    -e ASCEND_PROCESS_LOG_PATH=/probe/ascend-logs \
    -e SGLANG_DSV41_FUSED_PREFILL_WORKSPACE_CACHE=0 \
    -e "SGLANG_DSV41_FUSED_MOE_OPAPI=/task/$provider" \
    -e "SGLANG_DSV41_FUSED_MOE_PROVIDER=/task/${provider%/op_api/lib/libcust_opapi.so}" \
    --entrypoint /bin/bash "$image" -lc '
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        for env_file in /usr/local/Ascend/cann-9.2.0/opp/vendors/{customize,custom_transformer}/bin/set_env.bash; do
            if [[ -f "$env_file" ]]; then
                source "$env_file"
            fi
        done
        test -s "$SGLANG_DSV41_FUSED_MOE_PROVIDER/op_impl/ai_core/tbe/kernel/config/ascend910_93/binary_info_config.json"
        export ASCEND_CUSTOM_OPP_PATH="$SGLANG_DSV41_FUSED_MOE_PROVIDER:/task/compat/vendor_strict_host_g2:${ASCEND_CUSTOM_OPP_PATH:-}"
        export LD_LIBRARY_PATH="$SGLANG_DSV41_FUSED_MOE_PROVIDER/op_api/lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH"
        exec "$@"
    ' task18-fuseep torchrun --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=18766 \
    --nproc-per-node=16 /probe/fuseep_2560_probe.py \
    --binding "/task/$binding" --provider "/task/$provider" --output /probe/results)
printf '%s\n' "$container_id" >container.id
printf 'running-frozen-fuseep-ep16\n' >probe.phase
code=$(timeout 420 docker wait "$container_id")
[[ "$code" =~ ^[0-9]+$ ]]
(( code == 0 )) || exit "$code"
python3 -B - <<'PY'
from pathlib import Path
import json

measurements = [json.loads(Path(f"results/rank{rank}.json").read_bytes()) for rank in range(16)]
assert all(row["equal_bf16"] and row["local_expert_counts_exact"] for row in measurements)
assert [row["source_rows"] for row in measurements] == [2560] * 4 + [0] * 12
print(json.dumps({"rank_count": len(measurements), "records": measurements}, indent=2))
PY
printf 'fuseep-2560-synthetic-equivalence-verified\n' >probe.phase
