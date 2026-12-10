#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e "$1")
pool=$(realpath -e "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$3")
physical=$4
cd "$work"
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -e probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$work/npu-before.txt" 45 physical-device "$physical"
logical=$((physical * 2))
name="task18-eplb-remap-${work##*.}"
printf '%s\n' "$name" >container.name
status=0
dispatch=()
if [[ -f reference-dispatch.py && -f proposed-dispatch.py ]]; then
    dispatch=(--dispatch /probe/reference-dispatch.py /probe/proposed-dispatch.py)
fi
timeout --kill-after=20 300 docker run --rm --runtime ascend --network none --name "$name" \
    --cpus=4 --memory=10g --label task=TASK-18 --label "task18.run=$name" \
    -e "ASCEND_VISIBLE_DEVICES=$logical" -e OMP_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e TRITON_CACHE_DIR=/probe/triton-cache -v "$work:/probe" --entrypoint python3 "$image" \
    -B /probe/clone3_compat_exec.py python3 -Bu /probe/probe_fuseep_eplb_remap.py \
    /probe/placement.json /probe/fuseep-eplb-remap-result.json "${dispatch[@]}" >probe.log 2>&1 || status=$?
if [[ $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null || true) == true ]]; then
    docker wait "$name" >container.wait || true
fi
(( status == 0 )) || exit "$status"
[[ -s fuseep-eplb-remap-result.json ]]
