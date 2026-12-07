#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
legacy=$(realpath -- "$3")
cd -- "$stage"
sha256sum --check --quiet package.sha256 SHA256SUMS
exec {guard}>ep16-pair.lock
flock -n "$guard"

image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
current_name=""
finish() {
    local status=$?
    if [[ -n "$current_name" ]] && [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$current_name" 2>/dev/null || true) == "$current_name $image" ]]; then
        docker stop --time 20 "$current_name" >/dev/null 2>&1 || true
        docker rm "$current_name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >pair.exit.next
    mv -f pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
local_tools="$stage"
source "$stage/acquire_910c_node.sh"
TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_MAX_IDLE_HBM_MIB=16384 \
    acquire_910c_node "$pool" "$stage/npu-before.txt" 2700
[[ -z $(ss -Hl 'sport = :29658') ]]

order=(22 5 5 22)
for index in "${!order[@]}"; do
    split=${order[index]}
    out="$stage/arm-$index-split-$split"
    mkdir "$out" "$out/ascend"
    provider=$(realpath -- "$(cat "$stage/provider-$split.path")")
    [[ "$provider" == "$stage/provider-$split/"* ]]
    test -s "$provider/op_api/lib/libcust_opapi.so"
    current_name="task18-fuseep-${stage##*.}-arm-$index"
    printf '%s\n' "$index" >active-arm
    status=0
    timeout --kill-after=35 1200 docker run --rm --cidfile "$out/container.id" \
        --name "$current_name" --label task=TASK-18 --label "task18.run=$current_name" \
        --runtime ascend --security-opt seccomp=unconfined --network host --cpus 32 --memory 64g \
        -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
        -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 \
        -e ASCEND_PROCESS_LOG_PATH=/output/ascend -v "$out:/output" -v "$stage:/test:ro" \
        -v "$provider:/provider:ro" --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.2.0/set_env.sh
            export ASCEND_CUSTOM_OPP_PATH=/provider${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}
            export LD_LIBRARY_PATH=/provider/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
            export SGLANG_DSV41_FUSED_MOE_OPAPI=/provider/op_api/lib/libcust_opapi.so
            python3 -m torch.distributed.run --nproc_per_node=16 --master_addr=127.0.0.1 --master_port=29658 \
                /test/probe_fuseep_ep16_epilogue.py /test/fixture.json /test/fused.so \
                /provider/op_api/lib/libcust_opapi.so /output
        ' >"$out/device.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$out/device.exit"
    [[ "$status" == 0 ]] || exit "$status"
    current_name=""
    count=$(find "$out" -maxdepth 1 -name 'rank-??.json' -type f -printf 'x\n' | wc -l)
    [[ "$count" == 16 ]]
done
