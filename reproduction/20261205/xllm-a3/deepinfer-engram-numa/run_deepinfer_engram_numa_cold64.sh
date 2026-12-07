#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
measured=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
preceding_probe=$(realpath -- "$7")
cd "$stage"
exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >candidate.exit.next
    mv -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

base="$measured/geometry-128"
[[ $(cat "$measured/pair.exit") == 0 && $(cat "$measured/geometry-128.exit") == 0 ]]
prior_run=$(realpath -- "$(cat "$measured/geometry-128.path")")
[[ "$prior_run" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s  %s\n' 047f9023a722ffaa838e8f1ca124fb075adc3bdaaf7d0510059acac015a5004c \
    "$prior_run/aisbench/formal_65536_validated.json" | sha256sum --check --quiet
printf '%s  %s\n' 2fb526ed65d278e396a655924a467890569a3c8c87e237cf530dfafab1dcc8c2 \
    "$base/run_deepinfer_pr285_single.sh" | sha256sum --check --quiet
sha256sum --check --quiet input-tools.sha256

cp -a "$base" candidate
engram=packed-source/deepinfer/ascend_910c/runtime/engram_shared.py
python3 -B prepare_engram_numa_overlay.py "$base/$engram" "$stage/engram_shared.py"
cp -- "$stage/engram_shared.py" "candidate/$engram"
python3 - "$base" "$stage/candidate" "$engram" <<'PY' >source-difference.json
from hashlib import sha256
import json
from pathlib import Path
import sys

base, candidate = map(Path, sys.argv[1:3])
launcher = 'run_deepinfer_pr285_single.sh'
engram = sys.argv[3]
content = (base / launcher).read_text()
anchor = '  -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=18690'
if content.count(anchor) != 1:
    raise ValueError('Could not pinpoint the original DeepInfer Docker argument')
(candidate / launcher).write_text(content.replace(anchor, '  -e DEEPINFER_910C_ENGRAM_NUMA_NODES=all \\\n' + anchor, 1))

def manifest(root):
    return {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
            for path in root.rglob('*') if path.is_file()}

before, after = manifest(base), manifest(candidate)
if set(before) != set(after):
    raise ValueError('The copied runtime has different members')
changes = {path: [before[path], after[path]] for path in before if before[path] != after[path]}
if set(changes) != {launcher, engram}:
    raise ValueError('Unexpected changes outside Engram binding and its launch flag')
print(json.dumps({'changed_files': changes, 'engram_numa_nodes': 'all'}, indent=2))
PY
bash -n candidate/run_deepinfer_pr285_single.sh
(cd candidate && sha256sum --check --strict --quiet packed-overlay.sha256)

printf 'waiting-preceding-device-fixture\n' >candidate.phase
probe_pid=$(cat "$preceding_probe/probe.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding_probe/probe.exit" ]]; do
    kill -0 "$probe_pid"
    ((SECONDS < deadline)) || exit 75
    sleep 15
done

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=65536
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200 TASK18_DEEPINFER_PHASE_SECONDS=1800
export DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE=0
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/candidate"
unset TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_ROUTING_OVERLAY TASK18_DEEPINFER_PREFILL_OVERLAY
unset TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS

printf 'starting-formal-run\n' >candidate.phase
timeout --kill-after=50 18000 bash candidate/run_deepinfer_pr285_single.sh "$model" "$pool" formal >service.log 2>&1
run=$(realpath -- "$(cat "$root/log/active-deepinfer-pr285-single.txt")")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' "$run" >candidate.run
python3 -B audit_deepinfer_merge_model_pair.py audit "$run" "$root/aisbench-tools" --input-tokens 65536 \
    --expected-source-sha256 ce42987db6e7daac6131bf56bd620341e47b41c581972c29fca11263fd7dde20 >evaluation.json.next
mv -- evaluation.json.next evaluation.json
