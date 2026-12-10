#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
preceding=$(realpath -e -- "$2")
local_tools=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$5")
export local_tools TASK18_LEGACY_NPU_LOCK_DIR TASK18_MAX_IDLE_HBM_MIB=4096
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
printf 'waiting-for-dynamic-tokenizer-formal-result\n' >probe.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 10800))
until [[ -s "$preceding/trial.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]]
test -s "$preceding/paired-tokenizer.json"
source "$local_tools/acquire_910c_node.sh"
printf 'acquiring-node-for-isolated-device4\n' >probe.phase
acquire_910c_node "$pool" "$job/npu-before.txt" 1200
image=sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
name="task18-vllm034-qli-length-${job##*.}"
printf '%s\n' "$name" >container.name
printf 'running-cand-length-vs-legacy-metadata\n' >probe.phase
status=0
timeout --kill-after=20 300 docker run --rm --runtime ascend --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined -e ASCEND_VISIBLE_DEVICES=4 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$job:/diagnostic" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann-9.3.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
        vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        test -s "$vendor/op_api/lib/libcust_opapi.so"
        export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        exec python3 -Bu /diagnostic/probe_vllm034_candidate_length.py /diagnostic/device.json
    ' >device.log 2>&1 || status=$?
if docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
    docker wait "$name" >container.wait || true
fi
npu-smi info >npu-after.txt
(( status == 0 )) || exit "$status"
test -s device.json
printf 'qli-paired-device-receipt-ready\n' >probe.phase
