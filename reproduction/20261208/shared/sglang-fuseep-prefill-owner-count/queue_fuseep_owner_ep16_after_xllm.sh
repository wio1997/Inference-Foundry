#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
previous=$(realpath -e -- "$2")
local_probe=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$local_probe/queue.exit") == 0 && $(cat "$local_probe/probe.exit") == 0 ]]
sha256sum --check --strict fixture.sha256
printf '%s\n' '2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30  fuseep_dsv41.py' |
    sha256sum --check --strict

printf 'waiting-for-xllm-runtime-swa-pair\n' >queue.phase
pid=$(cat "$previous/pair.pid")
deadline=$((SECONDS+21600))
until [[ -s "$previous/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$previous/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$previous/pair.exit") == 0 ]] || exit 77

source ./acquire_910c_node.sh
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
acquire_910c_node "$pool" "$job/npu-before.txt" 1200
port=29206
[[ -z $(ss -Hl "sport = :$port") ]]
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
mkdir -- rank-results
printf 'running-fuseep-owner-counts-ep16\n' >queue.phase
name="task18-sglang-owner-ep16-${job##*.}"
printf '%s\n' "$name" >container.name
timeout --kill-after=15 720 docker run --rm --runtime ascend --network host --ipc host --cpus 40 --memory 100g \
    --name "$name" --label task=TASK-18 --label "task18.run=$name" \
    --security-opt seccomp=unconfined --ulimit core=0:0 \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e TRITON_CACHE_DIR=/probe/triton -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/probe:/sgl-workspace/sglang/python \
    -e "TASK18_OWNER_EP_PORT=$port" -v "$job:/probe" --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        cd /probe
        exec torchrun --nnodes=1 --nproc-per-node=16 --master-addr=127.0.0.1 \
            --master-port="$TASK18_OWNER_EP_PORT" probe_fuseep_owner_counts_ep16.py \
            fuseep_dsv41.py rank-results
    ' >probe-ep16.log 2>&1
python3 -B - <<'PY'
import json
from pathlib import Path
from statistics import median

root = Path("rank-results")
rows = [json.loads(f.read_text()) for f in sorted(root.glob("rank-*.json"))]
if [r["rank"] for r in rows] != list(range(16)) or not all(r["invalid_route_rejected"] for r in rows):
    raise ValueError("Incomplete EP16 validation")
metrics = []
for i, expected in enumerate(("uniform", "skew", "empty_source_rank")):
    cases = [row["cases"][i] for row in rows]
    if {case["distribution"] for case in cases} != {expected}:
        raise ValueError("Mismatched rank workloads")
    caps = {case["identical_capacity"] for case in cases}
    if len(caps) != 1:
        raise ValueError("Ranks disagree on accepted capacity")
    timing = {}
    for arm in ("legacy", "direct"):
        values = [case["capacity_probe_median_ms"][arm] for case in cases]
        timing[arm] = {"median_rank_ms": median(values), "slowest_rank_median_ms": max(values)}
    metrics.append({"case": expected, "identical_capacity": caps.pop(), "timing": timing})
with Path("owner-count-ep16-summary.json").open("x") as target:
    json.dump(metrics, target, indent=2)
    target.write("\n")
PY
printf 'fuseep-owner-counts-ep16-complete\n' >queue.phase
