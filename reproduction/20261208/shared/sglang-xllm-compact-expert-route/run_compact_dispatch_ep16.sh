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
route_width=${8:-6}
runtime=${9:-xllm93}
kind=${10:-analytic}
[[ "$route_width" == 6 || "$route_width" == 8 ]]
configurations=(reference:packed clamp10:packed clamp10:per-expert)
incumbent_mount=()
incumbent_provider=
incumbent_binding=
case "$kind" in
    analytic) ;;
    paired)
        [[ "$runtime" == sglang92 && "$route_width" == 6 ]]
        incumbent_root=$(realpath -e "${11}")
        incumbent_mount=(-v "$incumbent_root:/incumbent:ro")
        incumbent_provider=/incumbent/continuation_G58_provider_isolation_20261115/provider4/custom_transformer
        incumbent_binding=/incumbent/continuation_G57_binding_isolation_20261115/build/sglang_dsv41_fused_hidden.so
        configurations=(clamp10:per-expert)
        ;;
    *) exit 64 ;;
esac
case "$runtime" in
    xllm93)
        image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
        bridge_check=build
        ;;
    sglang92)
        image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
        bridge_check=verify
        ;;
    *) exit 64 ;;
esac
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
wait_job "$bridge" "$bridge_check"
[[ $(cat "$native/build.exit") == 0 && $(cat "$bridge/$bridge_check.exit") == 0 ]]
for arm in reference clamp10; do
    (cd "$native" && sha256sum --check --strict --quiet "$arm.output.sha256")
done
binding=$(python3 -B - "$bridge" "$native" "$runtime" <<'PY'
from hashlib import sha256
from pathlib import Path
import json
import sys
root = Path(sys.argv[1])
data = json.loads((root / "binding-build.json").read_bytes())
file = (root / data["compiled_binding"]).resolve(strict=True)
file.relative_to(root)
assert sha256(file.read_bytes()).hexdigest() == data["sha256"]
if sys.argv[3] == "sglang92":
    verified = json.loads((root / "sglang92-binding-verified.json").read_bytes())
    assert verified["binding_sha256"] == data["sha256"]
    for arm in ("reference", "clamp10"):
        api = Path(sys.argv[2]) / f"package-{arm}/packages/vendors/task18_xllm_compact/op_api/lib/libcust_opapi.so"
        assert sha256(api.read_bytes()).hexdigest() == verified["opapi_sha256"]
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
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s\n' "$image" >runtime.image

for configuration in "${configurations[@]}"; do
    IFS=: read -r arm layout <<<"$configuration"
    printf 'running-%s-%s\n' "$arm" "$layout" >probe.phase
    suffix=$(basename "$job" | cut -d. -f2)
    name=task18-compact-dispatch-$arm-$layout-$suffix
    provider=/package/packages/vendors/task18_xllm_compact
    mkdir -p "$job/results/$arm-$layout/ascend"
    opp="$provider"
    if [[ "$kind" == paired ]]; then
        opp="$provider:$incumbent_provider"
        probe=(/probe/compare_small_row_fuseep_ep16.py "$incumbent_binding"
               "$incumbent_provider/op_api/lib/libcust_opapi.so" "/binding/$binding" /output)
    else
        probe=(/probe/probe_compact_dispatch_ep16.py "$provider" "/binding/$binding" /output
               --layout "$layout" --route-width "$route_width")
        if [[ "$arm" == clamp10 ]]; then
            probe+=(--clamp10)
        fi
    fi
    status=0
    timeout --kill-after=30 600 docker run --rm --runtime ascend --network host --name "$name" \
        --cpus=24 --memory=64g --ulimit core=0:0 --label task=TASK-18 --label "task18.run=$name" \
        -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
        -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_IF_BASE_PORT=62004 \
        -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
        -e "ASCEND_CUSTOM_OPP_PATH=$opp" "${incumbent_mount[@]}" \
        -v "$native/package-$arm:/package:ro" -v "$bridge:/binding:ro" -v "$job:/probe:ro" \
        -v "$job/results/$arm-$layout:/output" --entrypoint python3 "$image" \
        -B /probe/clone3_compat_exec.py python3 -Bu /probe/run_compact_probe_ranks.py "${probe[@]}" \
        >"$arm-$layout.log" 2>&1 || status=$?
    if [[ $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null || true) == true ]]; then
        docker wait "$name" >"$arm-$layout.wait" || true
    fi
    (( status == 0 )) || exit "$status"
    [[ $(find "$job/results/$arm-$layout" -maxdepth 1 -name 'rank-??.json' -type f | wc -l) == 16 ]]
done
printf 'all-ep16-probes-verified\n' >probe.phase
