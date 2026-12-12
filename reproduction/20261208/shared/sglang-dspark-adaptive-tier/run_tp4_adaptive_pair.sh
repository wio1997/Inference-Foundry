#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
calibration=$(realpath -e "$5")
diagnostic=$(realpath -e "$6")
metrics_tools=$(realpath -e "$7")
cd "$job"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit && $(cat "$reference/pair.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
printf 'waiting-diagnostic\n' >pair.phase
deadline=$((SECONDS + 4200))
until [[ -s "$diagnostic/diagnostic.exit" ]]; do
    if ! kill -0 "$(cat "$diagnostic/controller.pid")" 2>/dev/null; then
        [[ -s "$diagnostic/diagnostic.exit" ]] || exit 76
    fi
    ((SECONDS < deadline)) || exit 75
    sleep 10
done
[[ $(cat "$diagnostic/diagnostic.exit") == 0 ]]
packed_graph=()
if [[ -f packed-graph-proof.json ]]; then
    packed_graph=(--graph-source native_decode_cuda_graph_runner.py --graph-proof packed-graph-proof.json)
fi
headroom=()
if [[ -f kv-capacity.txt ]]; then
    headroom=(--kv-capacity "$(cat kv-capacity.txt)")
fi
python3 -B - "$diagnostic" <<'PY'
import json
from pathlib import Path
import sys

diagnostic = Path(sys.argv[1])
result = json.loads((diagnostic / "diagnostic-audit.json").read_bytes())
source = json.loads((diagnostic / "source-binding.json").read_bytes())
headroom = Path("kv-capacity.txt")
assert source.get("requested_max_total_tokens") == (int(headroom.read_text()) if headroom.is_file() else None)
if headroom.is_file():
    assert result["reported_kv_capacity_per_dp"] == int(headroom.read_text())
proof = Path("packed-graph-proof.json")
if proof.is_file():
    assert source["ascend_packed_graph_sha256"] == json.loads(proof.read_bytes())["candidate_sha256"]
    assert result["steps_below_native_bucket_rows_on_all_active_ranks"] > 0
else:
    assert not source.get("ascend_packed_graph_sha256")
    assert result["steps_below_full_block_rows_on_all_active_ranks"] > 0
PY
printf 'staging\n' >pair.phase
control=$(mktemp -d "$job/control.XXXXXX")
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$control" >control.path
printf '%s\n' "$candidate" >candidate.path
python3 -B - "$reference/control" "$control" <<'PY' >control-binding.json
import json
from pathlib import Path
import sys

from stage_early_prefill import ACCEPTED, INPUTS, LAUNCH
from stage_fuseep_batch_validation_formal import digest
from stage_graph_query_readback import stage
from stage_tp4_adaptive_verification import apply_control_kv_capacity

control, candidate = [Path(arg) for arg in sys.argv[1:]]
proof = stage(control, candidate, ACCEPTED, LAUNCH, INPUTS,
              build_backend=None, run_label="tp4-verify-native")
kv_pin = Path("kv-capacity.txt")
requested = int(kv_pin.read_text()) if kv_pin.is_file() else None
apply_control_kv_capacity(candidate, requested)
print(json.dumps({**proof, "candidate_launch_sha256": digest(candidate / "launch.sh"),
                  "requested_max_total_tokens": requested}, indent=2))
PY
python3 -B stage_tp4_adaptive_verification.py "$reference/control" "$candidate" native_dspark_planner.py "$calibration" \
    --window-source native_dspark_verify_window.py --window-proof ascend-ragged-window-proof.json \
    --metadata-proof ascend-ragged-metadata-proof.json "${packed_graph[@]}" "${headroom[@]}" >candidate-binding.json
for role in control candidate; do
    arm=$(cat "$role.path")
    printf 'running-%s\n' "$role" >pair.phase
    bash "$arm/run_sglang_a3_tail_formal.sh" "$arm" "$reference/smoke-reference" \
        "$pool" "$legacy" "$reference/readiness-recipe" "" 65536 >"$role.log" 2>&1
    [[ $(cat "$arm/formal.exit") == 0 ]]
    cmp -- "$reference/control/fixed-answer-65536.json" "$arm/fixed-answer-65536.json"
    if [[ -f kv-capacity.txt ]]; then
        python3 -B - "$arm/runtime/baseline/sglang/server.log" "$(cat kv-capacity.txt)" <<'PY'
from pathlib import Path
import sys
from audit_tp4_adaptive_diagnostic import reported_kv_capacity

assert reported_kv_capacity(Path(sys.argv[1]).read_bytes()) == int(sys.argv[2])
PY
    fi
done
python3 -B audit_tp4_adaptive_pair.py "$job" "$metrics_tools" >paired.json.next
mv -- paired.json.next paired.json
printf 'audited\n' >pair.phase
