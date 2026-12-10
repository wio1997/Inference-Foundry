#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
native=$(realpath -e "$2")
bridge=$(realpath -e "$3")
previous=$(realpath -e "$4")
pool=$(realpath -e "$5")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$6")
preceding_probe=${7:-}
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -e probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

wait_job() {
    local directory=$1 prefix=$2 pid deadline
    pid=$(cat "$directory/$prefix.pid")
    deadline=$((SECONDS + 4800))
    until [[ -s "$directory/$prefix.exit" ]]; do
        ps -p "$pid" -o args= | grep -Fq "$directory/" || [[ -s "$directory/$prefix.exit" ]] || exit 76
        (( SECONDS < deadline )) || exit 75
        sleep 20
    done
}

printf 'waiting-for-cann-packages\n' >probe.phase
wait_job "$native" build
wait_job "$bridge" build
[[ $(cat "$native/build.exit") == 0 && $(cat "$bridge/build.exit") == 0 ]]
for arm in reference clamp10; do
    (cd "$native" && sha256sum --check --strict --quiet "$arm.output.sha256")
done
binding=$(python3 -B - "$bridge" <<'PY'
from hashlib import sha256
from pathlib import Path
import json
import sys
root = Path(sys.argv[1])
data = json.loads((root / "binding-build.json").read_bytes())
file = (root / data["compiled_binding"]).resolve(strict=True)
file.relative_to(root)
assert sha256(file.read_bytes()).hexdigest() == data["sha256"]
print(data["compiled_binding"])
PY
)

printf 'waiting-for-previous-npu-work\n' >probe.phase
wait_job "$previous" trial
if [[ -n "$preceding_probe" ]]; then
    wait_job "$(realpath -e -- "$preceding_probe")" probe
fi
previous_stage=$(cat "$previous/candidate.path" 2>/dev/null || true)
if [[ -n "$previous_stage" && -s "$previous_stage/name" ]]; then
    previous_name=$(cat "$previous_stage/name")
    [[ $(docker inspect --format '{{.State.Running}}' "$previous_name" 2>/dev/null || true) != true ]]
fi

source ./acquire_910c_node.sh
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$job/npu-before.txt" 900
[[ -z $(ss -Hl 'sport = :29597') ]]
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

for configuration in reference:packed clamp10:packed clamp10:per-expert; do
    IFS=: read -r arm layout <<<"$configuration"
    printf 'running-%s-%s\n' "$arm" "$layout" >probe.phase
    suffix=$(basename "$job" | cut -d. -f2)
    name=task18-compact-dispatch-$arm-$layout-$suffix
    provider=/package/packages/vendors/task18_xllm_compact
    mkdir -p "$job/results/$arm-$layout/ascend"
    arguments=()
    if [[ "$arm" == clamp10 ]]; then
        arguments+=(--clamp10)
    fi
    status=0
    timeout --kill-after=30 600 docker run --rm --runtime ascend --network host --name "$name" \
        --cpus=24 --memory=64g --ulimit core=0:0 --label task=TASK-18 --label "task18.run=$name" \
        -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
        -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_IF_BASE_PORT=62004 \
        -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
        -e "ASCEND_CUSTOM_OPP_PATH=$provider" \
        -v "$native/package-$arm:/package:ro" -v "$bridge:/binding:ro" -v "$job:/probe:ro" \
        -v "$job/results/$arm-$layout:/output" --entrypoint python3 "$image" \
        -B /probe/clone3_compat_exec.py python3 -m torch.distributed.run --nproc_per_node=16 \
        --master_addr=127.0.0.1 --master_port=29597 /probe/probe_compact_dispatch_ep16.py \
        "$provider" "/binding/$binding" /output --layout "$layout" "${arguments[@]}" \
        >"$arm-$layout.log" 2>&1 || status=$?
    if [[ $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null || true) == true ]]; then
        docker wait "$name" >"$arm-$layout.wait" || true
    fi
    (( status == 0 )) || exit "$status"
    [[ $(find "$job/results/$arm-$layout" -maxdepth 1 -name 'rank-??.json' -type f | wc -l) == 16 ]]
done
printf 'all-ep16-probes-verified\n' >probe.phase
