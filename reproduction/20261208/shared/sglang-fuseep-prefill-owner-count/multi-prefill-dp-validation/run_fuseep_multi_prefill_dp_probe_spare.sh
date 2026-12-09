#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "${1:?probe directory}")
pair=$(realpath -e -- "${2:?completed same-host pair directory}")
coord=$(realpath -e -- "${3:?shared coordinator directory}")
cd -- "$job"
exec {job_lock}>probe.lock
flock -n "$job_lock"

finish() {
    local rc=$?
    printf '%s\n' "$rc" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum -c --quiet inputs.sha256
[[ $(cat "$pair/pair.exit") == 0 && $(cat "$pair/analysis.exit") == 0 ]]
stage=$(realpath -e -- "$(cat "$pair/control.path")")
[[ "$stage" == "$pair/"* && -d "$stage/runtime" ]]
source "$stage/acquire_910c_node.sh"

prefix=baai910c-103
exec {node_lock}>>"$coord/$prefix-npu.lock"
flock -n "$node_lock" || exit 73
for physical in {0..7}; do
    exec {card_lock}>>"$coord/$prefix-card$physical.lock"
    flock -n "$card_lock" || exit 73
done
python3 -B - "$coord/$prefix-occupancy.json" <<'PY'
import json
from pathlib import Path
import sys

if json.loads(Path(sys.argv[1]).read_bytes())["claims"]:
    raise SystemExit("The shared node coordinator reports an active claim")
PY
deadline=$((SECONDS + 90))
npu-smi info >npu-before.txt
until task18_910c_node_idle npu-before.txt 4096; do
    [[ $(grep -c 'No running processes found' npu-before.txt || true) == 8 ]] || exit 73
    ((SECONDS < deadline)) || exit 73
    sleep 5
    npu-smi info >npu-before.txt
done
[[ -z $(ss -Hl 'sport = :29595') ]]
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
provider=/task/continuation_G58_provider_isolation_20261115/provider4/custom_transformer
binding=/task/continuation_G57_binding_isolation_20261115/build/sglang_dsv41_fused_hidden.so
test -s "$stage/runtime${provider#/task}"/op_api/lib/libcust_opapi.so
test -s "$stage/runtime${binding#/task}"
mkdir -p results/ascend
name=task18-fuseep-multi-prefill-${job##*.}
printf '%s\n' "$name" >container.name
printf '%s\n' running >probe.phase
status=0
timeout --kill-after=20 540 docker run --rm --name "$name" --cidfile "$job/container.id" \
    --runtime ascend --network host --security-opt seccomp=unconfined --cpus 32 --memory 64g \
    --label task=TASK-18 --label "task18.run=$name" \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_IF_BASE_PORT=62004 \
    -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
    -e SGLANG_DSV41_FUSED_MOE_ENABLE=1 -e "SGLANG_DSV41_FUSED_MOE_PROVIDER=$provider" \
    -e "SGLANG_DSV41_FUSED_MOE_OPAPI=$provider/op_api/lib/libcust_opapi.so" \
    -e "SGLANG_DSV41_FUSED_MOE_LIBRARY=$binding" \
    -v "$stage/runtime:/task:ro" -v "$job:/probe:ro" -v "$job/results:/output" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export PYTHONPATH="/probe:/task/baseline/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
        export ASCEND_CUSTOM_OPP_PATH="$SGLANG_DSV41_FUSED_MOE_PROVIDER${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        export LD_LIBRARY_PATH="$SGLANG_DSV41_FUSED_MOE_PROVIDER/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        exec python3 -m torch.distributed.run --nproc_per_node=16 --master_addr=127.0.0.1 --master_port=29595 \
          /probe/probe_fuseep_batch_validation.py /probe/fuseep_dsv41.py /output
    ' >device.log 2>&1 || status=$?
if docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
    # Keep the resource lock if the container has not terminated with the launcher.
    docker wait "$name" >container.wait || true
fi
npu-smi info >npu-after.txt
task18_910c_node_idle npu-after.txt 4096 || exit 73
(( status == 0 )) || exit "$status"
[[ $(find results -maxdepth 1 -name 'rank-??.json' -type f | wc -l) == 16 ]]
printf '%s\n' complete >probe.phase
