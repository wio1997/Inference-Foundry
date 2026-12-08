#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
preceding=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
known=$(realpath -- "$6")
peer=$7
archive=$8
[[ "$archive" =~ ^/[^[:space:]\'\"]+/deepinfer-a3\.tar\.zst$ ]]
[[ "$peer" =~ ^[A-Za-z0-9.]+$ ]]
cd -- "$stage"
exec {guard}>sequence.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >sequence.exit.next
    mv -- sequence.exit.next sequence.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet sequence-inputs.sha256

pid=$(cat "$preceding/queue.pid")
deadline=$((SECONDS + 20000))
printf 'waiting-same-host-original-sglang\n' >sequence.phase
until [[ -s "$preceding/queue.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
if [[ $(cat "$preceding/queue.exit") != 0 ]]; then
    printf 'classify-predecessor-container-exit-before-device-reuse\n' >sequence.phase
    exit 76
fi

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
if [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image" 2>/dev/null || true) != "$image arm64" ]]; then
    printf 'transferring-pinned-arm64-reference-image\n' >sequence.phase
    net=(-n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=6 -o "UserKnownHostsFile=$known")
    file=deepinfer-a3.tar.zst
    ssh "${net[@]}" "$peer" "cat '$archive'" >"$file.next"
    mv -- "$file.next" "$file"
    echo "e6eaef74e880d1f6c5f3d9cb07824ba54e7ba9138ea6757ee14849b19942e84f  $file" |
        ionice -c3 nice -n19 sha256sum --check --strict --quiet
    printf 'importing-reference-image-under-host-lease\n' >sequence.phase
    (
        source ./acquire_910c_node.sh
        export TASK18_LEGACY_NPU_LOCK_DIR="$legacy" local_tools="$stage"
        TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$stage/image-import-npu-before.txt" 2700
        timeout --kill-after=30 1800 bash -c 'set -o pipefail; zstd -dc "$1" | docker load' bash "$file" \
            >image-import.log 2>&1
        [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
    )
fi

export TASK18_VLLM_SPEC4_PROFILES='32768 65536 131072 262144'
printf 'starting-same-host-four-tier-vllm\n' >sequence.phase
bash ./run_spec4_on_reference_host.sh "$stage" "$model" "$pool" "$legacy" >reference-controller.log 2>&1
