#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
pair=$(realpath -e -- "$2")
local_tools=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$5")
export local_tools TASK18_LEGACY_NPU_LOCK_DIR TASK18_MAX_IDLE_HBM_MIB=4096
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

sha256sum --check --quiet --strict SHA256SUMS
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf 'waiting-for-cann92-two-device-vmm-read\n' >probe.phase
previous_pid=$(cat "$pair/probe.pid")
deadline=$((SECONDS + 3600))
until [[ -s "$pair/probe.exit" ]]; do
    ps -p "$previous_pid" -o pid= | grep -q '[0-9]' || [[ -s "$pair/probe.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$pair/probe.exit") == 0 ]]
python3 -B - "$pair/vmm-pair.stdout" <<'PY'
import json
from pathlib import Path
import sys

expected = "58dbca476494daf27883b9aedbadf7aa078753fb3d292fbdd650ef45251ca6f0"
records = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()
           if line.startswith("{")]
assert sorted(records, key=lambda row: row["rank"]) == [
    {"rank": rank, "device_read_sha256": expected, "method": "lookup", "allocation_released": True}
    for rank in (0, 1)
]
PY

source "$local_tools/acquire_910c_node.sh"
printf 'acquiring-node-for-16-rank-vmm-lookup\n' >probe.phase
acquire_910c_node "$pool" "$job/npu-before.txt" 1200
mkdir -p artifacts/ascend
name="task18-sglang-vmm-lookup-${job##*.}"
printf '%s\n' "$name" >container.name
printf 'running-sglang-lookup-over-both-backends\n' >probe.phase
status=0
timeout --kill-after=20 360 docker run --rm --name "$name" --cidfile "$job/container.id" \
    --runtime ascend --network none --security-opt seccomp=unconfined --cpus 24 --memory 24g \
    --ulimit core=0:0 --ulimit memlock=-1 --cap-add IPC_LOCK \
    --label task=TASK-18 --label "task18.run=$name" \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e ASCEND_PROCESS_LOG_PATH=/output/ascend -e TRITON_CACHE_DIR=/output/triton \
    -v "$job:/probe:ro" -v "$job/artifacts:/output" --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export PYTHONPATH="/probe${PYTHONPATH:+:$PYTHONPATH}"
        exec python3 -Bu -m torch.distributed.run --nproc-per-node=16 \
            --master-addr=127.0.0.1 --master-port=29596 /probe/probe_engram_vmm_lookup.py
    ' >device.jsonl 2>device.log || status=$?
if docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
    docker wait "$name" >container.wait || true
fi
npu-smi info >npu-after.txt
(( status == 0 )) || exit "$status"
printf 'complete\n' >probe.phase
