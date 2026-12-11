#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
runtime=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
cd "$job"
exec {lease}>probe.lock
flock -n "$lease"
[[ ! -e probe.exit && ! -e results ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
provider=continuation_G58_provider_isolation_20261115/provider4/custom_transformer
binding=continuation_G57_binding_isolation_20261115/build/sglang_dsv41_fused_hidden.so
printf '%s\n' \
    "5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea  $runtime/$provider/op_api/lib/libcust_opapi.so" \
    "c770f93b60054c0f10313f158a51f4e807c84a8ad39f78cbbfb9e16fa029db18  $runtime/$binding" |
    sha256sum --check --strict --quiet
printf '%s\n' \
    '20b6bee677b8b93ccc632da499bb539b53a86579fa4d6362cad7cab2abf9c5db  layer0-limited-fixture.json' \
    '9b83c789d72dafaf0059c9fd0f07322b334a25ab77e82cfd6a2c3ed1e4ec7f79  layer9-limited-fixture.json' \
    '4b16adc329f03aadb9d878bdb816a1db074050ba207dae387f3344e7bd05a6d3  layer19-limited-fixture.json' |
    sha256sum --check --strict --quiet

image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$job/npu-before.txt" 900
[[ -z $(ss -Hl 'sport = :29597') ]]
mkdir -p results/ascend
name="task18-sglang-rank-receive-${job##*.}"
printf '%s\n' "$name" >container.name
printf '%s\n' running-ep16 >probe.phase
timeout --kill-after=30 540 docker run --rm --runtime ascend --network host --name "$name" \
    --cpus=24 --memory=64g --ulimit core=0:0 --label task=TASK-18 --label "task18.run=$name" \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_IF_BASE_PORT=62004 \
    -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
    -e "ASCEND_CUSTOM_OPP_PATH=/ref/$provider" \
    -v "$runtime:/ref:ro" -v "$job:/probe:ro" -v "$job/results:/output" --entrypoint python3 "$image" \
    -B /probe/clone3_compat_exec.py python3 -Bu /probe/run_compact_probe_ranks.py \
    /probe/probe_rank_receive_capacity.py "/ref/$binding" "/ref/$provider/op_api/lib/libcust_opapi.so" /output \
    /probe/layer0-limited-fixture.json /probe/layer9-limited-fixture.json /probe/layer19-limited-fixture.json \
    >device.log 2>&1
[[ $(find results -maxdepth 1 -name 'layer-??-rank-??.json' -type f | wc -l) == 48 ]]
printf '%s\n' ep16-complete >probe.phase
