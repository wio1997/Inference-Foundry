#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
calibration=$(realpath -e "$5")
prior_pair=$(realpath -e "$6")
metrics_tools=$(realpath -e "$7")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
[[ $(cat "$prior_pair/pair.exit") == 0 ]]
python3 -B - "$prior_pair" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
prior = json.loads((root / "paired.json").read_bytes())
binding = json.loads((root / "candidate-binding.json").read_bytes())
proof = json.loads(Path("packed-graph-proof.json").read_bytes())
assert binding["ascend_packed_graph_sha256"] == proof["candidate_sha256"]
assert binding["requested_max_total_tokens"] == 800000
assert not binding["graph_diagnostics"]
assert prior["matched_requests"] == 32 and prior["matched_initial_wave"] == 16
assert prior["candidate"]["tps"] > prior["control"]["tps"]
PY

stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
printf 'staging\n' >run.phase
python3 -B stage_tp4_adaptive_verification.py "$reference/control" "$stage" native_dspark_planner.py "$calibration" \
    --window-source native_dspark_verify_window.py --window-proof ascend-ragged-window-proof.json \
    --metadata-proof ascend-ragged-metadata-proof.json --graph-source native_decode_cuda_graph_runner.py \
    --graph-proof packed-graph-proof.json --kv-capacity 950016 >source-binding.json
printf 'running-candidate\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/readiness-recipe" "" 65536 >candidate.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/control/fixed-answer-65536.json" "$stage/fixed-answer-65536.json"
python3 -B - "$stage" "$metrics_tools" <<'PY' >qualified.json.next
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sys

from audit_early_decode_readback_pair import client_metrics
from audit_tp4_adaptive_diagnostic import reported_kv_capacity

stage, tools = map(Path, sys.argv[1:])
accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
payload = json.loads(accepted.read_bytes())
for kind, count in (("warmup", 16), ("formal", 32)):
    phase, = (p for p in payload["phase_checks"] if p["phase"] == kind)
    assert phase["successful"] == count and not phase["steady_activity"]["observed_activity"]
    assert phase["exact_actual_inputs_match_shared_dataset"] and phase["SQLite_timestamp_contract"]["SQLite_contained_by_CLI_wall"]
log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
assert b"TASK18_TP4_TIER_GATHER " not in log and b"TASK18_TP4_TIER_GRAPH " not in log
assert b"DSpark ragged-verify scheduler enabled (mode=compact" in log and b"graph_tier=dp-gathered" in log
capacity = reported_kv_capacity(log)
assert capacity == 950016
read = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
streams, accepted_sha = read(accepted, load_times, 65536)
assert len(streams) == 32
metrics = client_metrics(streams)
assert abs(metrics["wall_s"] - phase["SQLite_timestamp_contract"]["duration_s"]) < .001
print(json.dumps({"scope":"Cold 64K same frozen inputs and quality gates with the 950,016-token pool. One candidate arm.",
                  "reported_kv_capacity_per_dp":capacity, "accepted_sha256":accepted_sha,
                  "fixed_answer_sha256":sha256((stage/"fixed-answer-65536.json").read_bytes()).hexdigest(), **metrics},
                 indent=2, allow_nan=False))
PY
mv -f -- qualified.json.next qualified.json
printf 'audited\n' >run.phase
