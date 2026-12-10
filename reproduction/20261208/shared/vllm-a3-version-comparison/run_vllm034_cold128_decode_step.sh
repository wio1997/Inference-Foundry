#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd "$job"
exec {guard}>trace.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trace.exit.next
    mv -f -- trace.exit.next trace.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-sglang-128k-native-graph\n' >trace.phase
pid=$(cat "$preceding/decode-export.pid")
deadline=$((SECONDS + 7200))
until [[ -s "$preceding/decode-export.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$preceding/decode-export.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/observation.exit") == 0 && $(cat "$preceding/decode-export.exit") == 0 ]] || exit 77
test -s "$preceding/decode-analysis/graph-replay.json"
device=$(python3 -B -c 'import json,sys; x=json.load(open(sys.argv[1])); assert 0<=x["rank"]<16; print(x["rank"])' \
    "$preceding/decode-analysis/graph-replay.json")
printf 'staging-primary-vllm-cold128-profile\n' >trace.phase
image=sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30
timeout 30 docker run --rm --runtime runc --network none --cpus 1 --memory 256m --entrypoint cat "$image" \
    /vllm-workspace/vllm-ascend/vllm_ascend/worker/worker.py >original-worker.py
timeout 30 docker run --rm -i --runtime runc --network none --cpus 1 --memory 256m \
    --entrypoint python3 "$image" -B - >scheduler-output-contract.json <<'PY'
import ast
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path

root, = find_spec("vllm").submodule_search_locations
source = (Path(root) / "v1/core/sched/output.py").read_bytes()
classes = {node.name: {item.target.id for item in node.body
                       if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)}
           for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
required = {"num_scheduled_tokens", "total_num_scheduled_tokens", "scheduled_new_reqs",
            "scheduled_cached_reqs", "scheduled_spec_decode_tokens"}
assert required <= classes["SchedulerOutput"]
assert {"req_ids", "num_computed_tokens"} <= classes["CachedRequestData"]
print(json.dumps({"source_sha256": sha256(source).hexdigest(), "fields": sorted(required)}))
PY
python3 -B prepare_vllm034_cold128_decode_step.py "$control" "$job/arm" "$job" "$model" "$device" >trace-prepare.json
export TASK18_VLLM_SPEC4_PROFILES=131072 TASK18_MAX_IDLE_HBM_MIB=4096
printf 'running-vllm-128k-device-diagnostic\n' >trace.phase
bash arm/run_spec4_on_reference_host.sh "$job/arm" "$model" "$pool" "$legacy" >trace-controller.log 2>&1
[[ $(cat arm/reference.exit) == 0 ]]
profile=arm/foundry-runs/spec4/runtime/task18-decode-profile/device$device
python3 -B - "$profile/member.json" "$device" <<'PY'
import json
from pathlib import Path
import sys

member = json.loads(Path(sys.argv[1]).read_bytes())
assert member["status"] == "paired execute and sample captured" and "stop_error" not in member
assert member["local_running_requests"] == 4 and member["device_id"] == int(sys.argv[2])
assert member["execute_start_ns"] < member["execute_end_ns"] <= member["sample_start_ns"] < member["sample_end_ns"]
PY
test -n "$(find "$profile" -maxdepth 1 -type d -name '*_ascend_pt' -print -quit)"
printf 'vllm-cold128-paired-device-raw-ready\n' >trace.phase
