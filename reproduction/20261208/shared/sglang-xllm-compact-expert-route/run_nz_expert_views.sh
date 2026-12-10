#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e "$1")
pool=$(realpath -e "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$3")
physical=$4
fixture=${5:-views}
case "$fixture" in
    views) command=(/probe/probe_nz_expert_views.py) ;;
    compact-layout) command=(/probe/probe_compact_weight_views.py /probe/compact-weight-view-fixture.json) ;;
    *) exit 64 ;;
esac
cd "$work"
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -e probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$work/npu-before.txt" 30 physical-device "$physical"
logical=$((physical * 2))
suffix=$(basename "$work" | cut -d. -f2)
name=task18-nz-expert-view-$suffix
printf '%s\n' "$name" >container.name
status=0
timeout --kill-after=15 180 docker run --rm --runtime ascend --network none --name "$name" \
    --cpus=2 --memory=8g --label task=TASK-18 --label "task18.run=$name" \
    -e "ASCEND_VISIBLE_DEVICES=$logical" -e OMP_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -v "$work:/probe:ro" --entrypoint python3 "$image" \
    -B /probe/clone3_compat_exec.py python3 -B "${command[@]}" >result.json.next 2>probe.log || status=$?
if [[ $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null || true) == true ]]; then
    docker wait "$name" >container.wait || true
fi
(( status == 0 )) || exit "$status"
mv -f result.json.next result.json
