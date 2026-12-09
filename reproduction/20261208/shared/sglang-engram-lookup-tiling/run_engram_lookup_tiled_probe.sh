#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
prior=$(realpath -e -- "$2")
coord=$(realpath -e -- "$3")
script=${4:-probe_engram_lookup_tiled.py}
case "$script" in
    probe_engram_lookup_tiled.py|probe_engram_lookup_rowloop.py) ;;
    *) exit 64 ;;
esac
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$prior/device-diagnostic.exit") == 0 ]]
stage=$(realpath -e -- "$(cat "$prior/candidate.path")")
[[ "$stage" == "$prior/"* && $(cat "$stage/formal.exit") == 0 ]]
[[ -z $(docker ps --filter "name=task18-sglang-batch-route-${stage##*.}" --format '{{.Names}}') ]]
g31="$stage/runtime/compat/runtime/g31"
printf '%s\n' \
    "ce85018056e3b4391ef404469eed31c595824663790c895a9fc72e4125861059  $g31/engram_npu_uva.py" \
    "fa15abe89811666ee3cd1c8a696a08ae5a36ce60ab9035191a13532817184d56  $g31/engram_npu_uva_kernel.py" |
    sha256sum --check --strict --quiet
source "$stage/acquire_910c_node.sh"
prefix=baai910c-103
exec {node_lock}>>"$coord/$prefix-npu.lock"
flock -n "$node_lock" || exit 73
for physical in {0..7}; do
    exec {card_lock}>>"$coord/$prefix-card$physical.lock"
    flock -n "$card_lock" || exit 73
done
python3 -B - "$coord/$prefix-occupancy.json" <<'PY'
import json
from pathlib import Path
import sys

if json.loads(Path(sys.argv[1]).read_bytes())["claims"]:
    raise SystemExit("Another run owns the node")
PY
deadline=$((SECONDS + 90))
npu-smi info >npu-before.txt
until task18_910c_node_idle npu-before.txt 4096; do
    [[ $(grep -c 'No running processes found' npu-before.txt || true) == 8 ]] || exit 73
    ((SECONDS < deadline)) || exit 73
    sleep 5
    npu-smi info >npu-before.txt
done

image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
mkdir -p artifacts/ascend
name="task18-engram-lookup-tile-${job##*.}"
printf '%s\n' "$name" >container.name
printf '%s\n' running-engram-lookup-tiling >probe.phase
status=0
timeout --kill-after=20 300 docker run --rm --name "$name" --cidfile "$job/container.id" \
    --runtime ascend --network none --security-opt seccomp=unconfined --cpus 4 --memory 8g \
    --ulimit core=0:0 --ulimit memlock=-1 --cap-add IPC_LOCK \
    --label task=TASK-18 --label "task18.run=$name" \
    -e ASCEND_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
    -e TRITON_CACHE_DIR=/output/triton -e "ENGRAM_PROBE_SCRIPT=$script" \
    -v "$job:/probe:ro" -v "$g31:/g31:ro" \
    -v "$job/artifacts:/output" --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export PYTHONPATH="/probe:/g31${PYTHONPATH:+:$PYTHONPATH}"
        exec python3 -Bu "/probe/$ENGRAM_PROBE_SCRIPT"
    ' >device.jsonl 2>device.log || status=$?
if docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
    docker wait "$name" >container.wait || true
fi
npu-smi info >npu-after.txt
(( status == 0 )) || exit "$status"
printf '%s\n' complete >probe.phase
