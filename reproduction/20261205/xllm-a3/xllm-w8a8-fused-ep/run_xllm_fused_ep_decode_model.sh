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

previous=$(realpath -- "$(cat fused-prefill-proof.path)")
[[ "$previous" == "$root/log/xllm-fused-ep-prefill-model."* ]]
exec {previous_guard}<"$previous/model-probe.lock"
flock -s -w 180000 "$previous_guard"
test "$(cat "$previous/model-probe.exit")" = 0
python3 -B - "$previous/fused-prefill-witness.json" <<'PY'
import json
from pathlib import Path
import sys

rows = json.loads(Path(sys.argv[1]).read_bytes())["ranks"]
assert {row["rank"] for row in rows} == set(range(16))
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
python3 -B - "$run" <<'PY' >fused-decode-witness.json.next
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

run = Path(sys.argv[1])
marker = re.compile(r"TASK18_W8A8_FUSED_DECODE device=\S+ bucket_rows=(\d+) dispatch_rows=(\d+) capturing=(\d+)")
rows = []
for rank in range(16):
    data = (run / f"rank-{rank}.log").read_bytes()
    observed = {tuple(map(int, match)) for match in marker.findall(data.decode(errors="replace"))}
    captured = sorted((bucket, dispatch) for bucket, dispatch, capturing in observed if capturing)
    if not any(bucket >= 5 and dispatch > 0 for bucket, dispatch in captured):
        raise ValueError(f"No fused Decode graph capture for rank {rank}")
    rows.append({"rank": rank, "log_sha256": sha256(data).hexdigest(), "captured": captured})
print(json.dumps({"scope": "16-rank model diagnostic, no performance score", "ranks": rows}, indent=2))
PY
mv -- fused-decode-witness.json.next fused-decode-witness.json
