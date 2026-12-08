#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
preceding=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
known_hosts=$(realpath -- "$6")
peer=$7
asset_relay=$8
image_relay=$9
frozen_inputs=$(realpath -- "${10}")
[[ "$peer" =~ ^[A-Za-z0-9.]+$ ]]
[[ "$asset_relay" =~ ^/[A-Za-z0-9_./-]+/payload\.tar\.gz$ ]]
[[ "$image_relay" =~ ^/[A-Za-z0-9_./-]+/xllm-arm64\.tar\.zst$ ]]
cd -- "$root"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet queue-inputs.sha256
pid=$(cat "$preceding/queue.pid")
deadline=$((SECONDS + 36000))
printf 'waiting-same-host-deepinfer-four-tiers\n' >queue.phase
until [[ -s "$preceding/queue.exit" ]]; do
    kill -0 "$pid" || [[ -s "$preceding/queue.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
if [[ $(cat "$preceding/queue.exit") != 0 ]]; then
    printf 'classify-predecessor-container-exit-before-device-reuse\n' >queue.phase
    exit 76
fi

net=(-n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=6 -o "UserKnownHostsFile=$known_hosts")
receive() {
    local remote_path=$1 file=$2 expected_sha=$3
    if [[ ! -f "$file" ]]; then
        timeout --kill-after=10 1800 ssh "${net[@]}" "$peer" "cat '$remote_path'" >"$file.next"
        mv -- "$file.next" "$file"
    fi
    printf '%s  %s\n' "$expected_sha" "$file" | sha256sum --check --strict --quiet
}

printf 'staging-verified-xllm-engine-and-a3-image\n' >queue.phase
receive "$asset_relay" payload.tar.gz 257cbb00d706d75af0fdbab7ae796005ae20c6a1234edb36283205175cc9b059
tar --no-same-owner --touch -xzf payload.tar.gz
stage="$root/pr3011-cold-tier.706PO3"
runner="$root/run-pr3011-colocated-dp-dspark-706PO3.sh"
{
    printf '%s  %s\n' 0f140eff0467b974b28016548340a4cddbebbe395096947ec077ab629569bc1f "$runner"
    printf '%s  %s\n' 992bb01436183d1e270654ad6449c62cd730261139ddea09d9a926cf68f799f8 "$stage/deepseek_v41.py"
    printf '%s  %s\n' abaac5f8c9e505b0f59917802455e488f53ac76c07485a223ef5445984bbbd2f "$stage/deepseek_v41_engram.py"
    printf '%s  %s\n' 563945261bb7d7a6e62527382149caa389da88ab32406a0e50b5cada1a9596fd "$stage/xllm"
} >relocated-engine.sha256
sha256sum --check --strict --quiet relocated-engine.sha256
bash -n "$runner"
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
mkdir -p datasets-verified
cp --reflink=auto -- "$frozen_inputs"/{formal,warmup}_input_{32768,65536,131072,262144}.jsonl datasets-verified/
sha256sum --check --strict --quiet workload.sha256
awk -F '\t' '{print $2 "  datasets-verified/" $1}' log/datasets-verified.tsv |
    sha256sum --check --strict --quiet

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
if [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image" 2>/dev/null || true) != "$image arm64" ]]; then
    receive "$image_relay" xllm-arm64.tar.zst c1ec8bd94bdcf5321195bcb747e47695b9a04d50abed8096d4f65e0c81c593a4
    printf 'importing-xllm-image-under-host-lease\n' >queue.phase
    (
        source ./acquire_910c_node.sh
        export TASK18_LEGACY_NPU_LOCK_DIR="$legacy" local_tools="$root"
        TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$root/image-import-npu-before.txt" 2700
        timeout --kill-after=30 1800 bash -c 'set -o pipefail; zstd -dc xllm-arm64.tar.zst | docker load' >image-import.log 2>&1
    )
fi
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$stage/deepseek_v41_engram.py" TASK18_XLLM_PR3011_TRITON_SEED="$stage"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py" TASK18_XLLM_PR3011_KV_HEADROOM=1
touch -- "$root/log/cold32-benchmark.lock"
printf 'starting-repaired-xllm-cold128-four-proposals\n' >queue.phase
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 131072
