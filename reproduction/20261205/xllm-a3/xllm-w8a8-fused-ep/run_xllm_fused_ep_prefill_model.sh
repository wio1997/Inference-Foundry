#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
pool=$(realpath -- "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$4")
cd "$stage"
exec {guard}>model-probe.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >model-probe.exit.next; mv -- model-probe.exit.next model-probe.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet preparation.sha256

previous=$(realpath -- "$(cat fused-device-proof.path)")
[[ "$previous" == "$root/log/xllm-fused-ep-primary."* ]]
exec {previous_guard}<"$previous/probe.lock"
flock -s -w 165000 "$previous_guard"
test -s "$previous/probe.exit"
test "$(cat "$previous/nd.exit")" = 0
python3 -B - "$previous/nd.jsonl" <<'PY'
import json
from pathlib import Path
import sys

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.startswith("{")]
assert len(rows) == 8
assert {(row["rank"], row["rows"]) for row in rows} == {(r, s) for r in range(4) for s in (5, 20)}
assert all(row["received_counts_match"] and row["weight_layout"] == "ND"
           and len(row["graph_max_abs"]) == 4 for row in rows)
PY
exec {previous_guard}<&-

export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_LOCAL_ACL_BENCH=1 TASK18_XLLM_ACL_TRIAL_STAGE="$(cat "$root/trial.path")"
export TASK18_XLLM_ENGRAM_HASH_STATE="$root/engram/engram_hash_state.bin"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=3600 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS=5400 TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS=5400
export TASK18_XLLM_GROUPED_QLI_RUNTIME="$(cat candidate.path)" TASK18_XLLM_GROUPED_QLI_ARM=int8
export TASK18_XLLM_PAGED_VERIFY_BUCKETS=1 TASK18_XLLM_SHARED_KV_PREFILL=1
timeout --kill-after=40 9600 bash ./run-grouped-profile.sh "$(cat "$root/model.path")" \
    "$pool" "$root/benchmark.lock" 32768

run=$(realpath -- "$(cat active-diagnostic.path)")
[[ "$run" == "$root/xllm-v41-acl-trial."* ]]
python3 -B ./verify_qli_v3_model_witness.py "$run" >native-witness.json.next
mv -- native-witness.json.next native-witness.json
python3 -B - "$run" <<'PY' >fused-prefill-witness.json.next
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

run = Path(sys.argv[1])
marker = re.compile(r"TASK18_W8A8_FUSED_PREFILL device=\S+ local_rows=(\d+) dispatch_rows=(\d+) tiles=(\d+)")
rows = []
for rank in range(16):
    data = (run / f"rank-{rank}.log").read_bytes()
    observed = [list(map(int, item)) for item in marker.findall(data.decode(errors="replace"))]
    if not any(local_rows >= 1024 and dispatch_rows > 0 for local_rows, dispatch_rows, _ in observed):
        raise ValueError(f"No real large Prefill witness for rank {rank}")
    rows.append({"rank": rank, "log_sha256": sha256(data).hexdigest(), "witnesses": observed})
print(json.dumps({"scope": "16-rank model diagnostic, no performance score", "ranks": rows}, indent=2))
PY
mv -- fused-prefill-witness.json.next fused-prefill-witness.json
