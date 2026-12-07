#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
measured=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
cd -- "$stage"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
port=18167
name=''
arm=''

cleanup() {
    if [[ -n "$name" && $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 40 "$name" >/dev/null 2>&1 || true
        docker logs "$name" >"$arm/docker.log" 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
}

finish() {
    local status=$?
    cleanup
    printf '%s\n' "$status" >quality.exit.next
    mv -- quality.exit.next quality.exit
}
trap finish EXIT
trap 'exit 143' TERM
test "$(cat "$measured/pair.exit")" = 0
(cd "$measured" && sha256sum --check --quiet SHA256SUMS)
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
sha256sum --check --quiet SHA256SUMS
exec {guard}>quality.lock
flock -n "$guard"

python3 audit_sglang_retrieval_quality.py prepare "$stage" "$measured" >launch-witness.json

local_tools="$stage"
source "$stage/acquire_910c_node.sh"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$stage/npu-before.txt" 2700

for split in 22 5; do
    arm="$stage/split-$split"
    name=$(cat "$arm/name")
    [[ -z $(ss -Hl "sport = :$port") ]]
    bash "$arm/launch.sh" >"$arm/server.log" 2>&1 &
    launch=$!
    deadline=$((SECONDS + 1200))
    until curl --noproxy '*' --fail --silent --max-time 8 "http://127.0.0.1:$port/health" >"$arm/health.txt"; do
        kill -0 "$launch" && ((SECONDS < deadline)) || exit 76
        sleep 15
    done
    curl --noproxy '*' --fail --silent --max-time 8 "http://127.0.0.1:$port/v1/models" >"$arm/models.json"
    python3 "$measured/verify_sglang_fuseep_mapped.py" "$name" "$measured/launch-preflight.json" "$split" >"$arm/provider-mapped.json"
    docker inspect --format '{{.Image}}' "$name" >"$arm/image.txt"
    for length in 32768 262144 65536 131072; do
        timeout --kill-after=20 1200 docker exec -i --env no_proxy=127.0.0.1,localhost "$name" \
            python3 -B - "$split" --input-tokens "$length" --url "http://127.0.0.1:$port/v1/completions" \
            <"$stage/probe_deepinfer_head32_quality.py" >"$arm/retrieval-$length.json.next"
        mv -- "$arm/retrieval-$length.json.next" "$arm/retrieval-$length.json"
    done
    cleanup
    name=''
done
python3 audit_sglang_retrieval_quality.py audit "$stage" "$measured" >quality-audit.json.next
mv -- quality-audit.json.next quality-audit.json
