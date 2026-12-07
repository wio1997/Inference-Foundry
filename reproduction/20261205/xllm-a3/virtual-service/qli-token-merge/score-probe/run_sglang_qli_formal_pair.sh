#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
legacy=$(realpath -- "$3")
recipe=$(realpath -- "$4")
cd "$stage"
exec {guard}>pair.lock
flock -n "$guard"
test -s preflight.json
sha256sum --check --quiet preparation.sha256

image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
model=$(cat model.path)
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
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

local_tools=$stage
source "$stage/acquire_910c_node.sh"
TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_MAX_IDLE_HBM_MIB=16384 \
    acquire_910c_node "$pool" "$stage/npu-before.txt" 7200

for variant in original selected-group; do
    arm="$stage/$variant"
    name=$(cat "$arm/name")
    runtime=$(cat "$arm/runtime.path")
    test ! -e "$runtime/baseline/sglang/server.log"
    [[ -z $(ss -Hl 'sport = :18167') ]]
    printf '%s\n' "$variant" >active-arm
    bash "$arm/launch.sh" >"$runtime/baseline/sglang/server.log" 2>&1 &
    launch=$!
    deadline=$((SECONDS + 3600))
    until curl -fsS --noproxy '*' --max-time 8 http://127.0.0.1:18167/health >"$arm/health.txt.next" 2>/dev/null; do
        kill -0 "$launch" && ((SECONDS < deadline)) || exit 76
        sleep 15
    done
    mv -- "$arm/health.txt.next" "$arm/health.txt"
    python3 "$recipe/check_ready.py" --engine sglang --container "$name" >"$arm/ready.json"
    status=0
    timeout --kill-after=40 4200 python3 "$runtime/run_benchmark.py" --engine sglang \
        --runtime-root "$runtime" --model-path "$model" --server-container "$name" \
        --benchmark-lock "$stage/aisbench.lock" --profiles 262144 --execute >"$arm/aisbench.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$arm/benchmark.exit"
    cleanup
    name=''
    [[ "$status" == 0 ]] || exit "$status"
done
