#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
legacy=$(realpath -- "$3")
recipe=$(realpath -- "$4")
shift 4
prepare_inputs=()
if [[ "${1:-}" == --prepare ]]; then
    prepare_inputs=("$2" "$3" "$4")
    shift 4
fi
splits=(22 5)
if [[ "${1:-}" == --split ]]; then
    [[ "$2" == 22 || "$2" == 5 ]]
    splits=("$2")
    shift 2
fi
if (( $# == 0 )); then
    set -- 32768
fi
for length in "$@"; do
    [[ "$length" == 32768 || "$length" == 65536 || "$length" == 131072 || "$length" == 262144 ]]
done
profiles=("$@")
cd -- "$stage"
if (( ${#prepare_inputs[@]} )); then
    sha256sum --check --quiet preparation.sha256
fi
exec {guard}>pair.lock
flock -n "$guard"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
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
    mv -f pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
local_tools="$stage"
source "$stage/acquire_910c_node.sh"
TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_MAX_IDLE_HBM_MIB=16384 \
    acquire_910c_node "$pool" "$stage/npu-before.txt" 2700
if (( ${#prepare_inputs[@]} )); then
    bash "$stage/prepare_sglang_fuseep_model_pair_inputs.sh" "$stage" "${prepare_inputs[@]}"
fi
test "$(cat preflight.exit)" = 0
sha256sum --check --quiet SHA256SUMS
model=$(cat model.path)

for split in "${splits[@]}"; do
    arm="$stage/split-$split"
    name=$(cat "$arm/name")
    runtime=$(cat "$arm/runtime.path")
    test ! -e "$runtime/baseline/sglang/server.log"
    [[ -z $(ss -Hl 'sport = :18167') ]]
    printf '%s\n' "$split" >active-split
    bash "$arm/launch.sh" >"$runtime/baseline/sglang/server.log" 2>&1 &
    launch=$!
    deadline=$((SECONDS + 3600))
    until curl -fsS --noproxy '*' --max-time 8 http://127.0.0.1:18167/health >"$arm/health.txt.next" 2>/dev/null; do
        kill -0 "$launch" && ((SECONDS < deadline)) || exit 76
        sleep 15
    done
    mv -f "$arm/health.txt.next" "$arm/health.txt"
    curl -fsS --noproxy '*' --max-time 8 http://127.0.0.1:18167/v1/models >"$arm/models.json"
    python3 "$recipe/check_ready.py" --engine sglang --container "$name" >"$arm/ready.json"
    python3 "$stage/probe_sglang_fusion_prefill.py" "$arm/models.json" "$arm/prefill-smoke.json"
    python3 "$stage/verify_sglang_fuseep_mapped.py" "$name" "$stage/launch-preflight.json" "$split" >"$arm/provider-mapped.json"
    status=0
    timeout --kill-after=40 5400 python3 "$runtime/run_benchmark.py" --engine sglang \
        --runtime-root "$runtime" --model-path "$model" --server-container "$name" \
        --benchmark-lock "$stage/aisbench.lock" --profiles "${profiles[@]}" --execute >"$arm/aisbench.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$arm/benchmark.exit"
    cleanup
    name=''
    [[ "$status" == 0 ]] || exit "$status"
done
