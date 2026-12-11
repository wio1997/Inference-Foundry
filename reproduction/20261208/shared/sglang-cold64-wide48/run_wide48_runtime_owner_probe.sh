#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
stage=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
shift 4
cases=("$@")
if (( ${#cases[@]} == 0 )); then cases=(1 2); fi
cd "$job"
exec {guard}>dispatch-probe.lock
flock -n "$guard"
[[ ! -f probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum -c --strict --quiet SHA256SUMS
binding=continuation_G57_binding_isolation_20261115/build/sglang_dsv41_fused_hidden.so
vendor=continuation_G58_provider_isolation_20261115/provider4/custom_transformer
opapi="$vendor/op_api/lib/libcust_opapi.so"
[[ $(sha256sum "$stage/$binding" | cut -d' ' -f1) == c770f93b60054c0f10313f158a51f4e807c84a8ad39f78cbbfb9e16fa029db18 ]]
[[ $(sha256sum "$stage/$opapi" | cut -d' ' -f1) == 5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea ]]
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect -f '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
TASK18_MAX_IDLE_HBM_MIB=4096 acquire_910c_node "$pool" "$job/npu-before.txt" 180 full
devices=()
for id in {0..15}; do devices+=(--device "/dev/davinci$id"); done
visible=$(seq -s, 0 15)
mkdir -p "$job/results/ascend" "$job/results/tmp" "$job/results/triton"

for case_id in "${cases[@]}"; do
    [[ "$case_id" =~ ^[12]$ ]]
    port=$((61800 + case_id * 100))
    [[ -z $(ss -Hl "sport >= :$port and sport <= :$((port + 31))") ]] || exit 73
    npu-smi info >"npu-before-case-$case_id.txt"
    task18_910c_node_idle "npu-before-case-$case_id.txt" 4096 || exit 73
    name="task18-wide48-owner-${job##*.}-case$case_id"
    printf '%s\n' "$name" >container.name
    printf '%s\n' "$case_id" >probe.phase
    code=0
    timeout --kill-after=30 480 docker run --rm --name "$name" --runtime runc \
        --network host --ipc host --privileged "${devices[@]}" \
        --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        --label task=TASK-18 --label "task18.run=$name" \
        -e "ASCEND_RT_VISIBLE_DEVICES=$visible" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e "HCCL_IF_BASE_PORT=$port" \
        -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
        -e TMPDIR=/output/tmp -e TRITON_CACHE_DIR=/output/triton \
        -e PYTHONDONTWRITEBYTECODE=1 -e SGLANG_DSV41_FUSED_MOE_ENABLE=1 \
        -e "SGLANG_DSV41_FUSED_MOE_PROVIDER=/assets/$vendor" \
        -e "SGLANG_DSV41_FUSED_MOE_OPAPI=/assets/$opapi" \
        -e "SGLANG_DSV41_FUSED_MOE_LIBRARY=/assets/$binding" \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v "$stage:/assets:ro" -v "$job:/probe:ro" -v "$job/results:/output" \
        --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.2.0/set_env.sh
            p=$SGLANG_DSV41_FUSED_MOE_PROVIDER
            export ASCEND_CUSTOM_OPP_PATH="$p${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
            export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$p/op_api/lib:${LD_LIBRARY_PATH:-}"
            exec python3 -B -m torch.distributed.run --standalone --nproc-per-node=16 \
                /probe/probe_wide48_runtime_owner.py "$SGLANG_DSV41_FUSED_MOE_LIBRARY" "$SGLANG_DSV41_FUSED_MOE_OPAPI" /output --case "$1"
        ' ep16 "$case_id" >"device-case-$case_id.log" 2>&1 || code=$?
    if [[ $(docker inspect -f '{{index .Config.Labels "task18.run"}} {{.Image}} {{.State.Running}}' "$name" 2>/dev/null || true) == "$name $image true" ]]; then
        docker wait "$name" >"container-case-$case_id.wait"
    fi
    printf '%s\n' "$code" >"case-$case_id.exit"
    (( code == 0 )) || exit "$code"
    [[ $(find results -maxdepth 1 -type f -name "case-$case_id-rank-??.json" | wc -l) == 16 ]]
done
printf 'complete\n' >probe.phase
