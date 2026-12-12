#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
selected=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
tools=$(realpath -e "$6")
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

arm=$(realpath -e "$(cat candidate.path)")
[[ "$arm" == "$job"/candidate.* ]]
printf 'waiting-for-verified-node-scope\n' >run.phase
bash "$arm/run_sglang_a3_tail_formal.sh" "$arm" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 262144 >formal.log 2>&1
[[ $(cat "$arm/formal.exit") == 0 ]]
cmp -- "$selected/fixed-answer-262144.json" "$arm/fixed-answer-262144.json"
log="$arm/runtime/baseline/sglang/server.log"
grep -q 'TASK18_ORDERED_TOKENIZER workers=4' "$log"
python3 -B - "$selected" "$arm" "$tools" <<'PY' >comparison.json.next
from hashlib import sha256
import json
from pathlib import Path
import sys

from audit_c256_npu_seq_readback import PROFILES, audit
from stage_c256_ordered_tokenizer import STANDBY_ACCEPTED
from stage_c256_prefill_two_waves import QUALITY
from stage_c256_two_wave_tokenizer import TWO_WAVE_ACCEPTED

selected, candidate, tools = map(Path, sys.argv[1:])
receipt, = (selected / "runtime/results/sglang").glob("*/accepted_phases.json")
digest = sha256(receipt.read_bytes()).hexdigest()
assert digest in (STANDBY_ACCEPTED, TWO_WAVE_ACCEPTED)
PROFILES[262144] = (digest, QUALITY)
report = audit(selected, candidate, tools, candidate_label="ordered_tokenizer")
for name, root in (("selected", selected), ("ordered_tokenizer", candidate)):
    snapshot, = (root / "runtime/results/sglang").glob("*/accepted_phases.json")
    formal, = (row for row in json.loads(snapshot.read_bytes())["phase_checks"]
               if row["phase"] == "formal")
    window = formal["SQLite_timestamp_contract"]
    first, last = window["SQLite_first_request_wall"], window["SQLite_last_request_wall"]
    raw_routes = (root / "runtime/refill_route_audit.jsonl").read_bytes()
    matched = sorted((row for row in map(json.loads, raw_routes.splitlines())
                      if first <= row["wall"] <= last), key=lambda row: row["wall"])
    assert len(matched) == len({row["rid"] for row in matched}) == 32
    report[name]["route_log_sha256"] = sha256(raw_routes).hexdigest()
    report[name]["initial_routes_offset_s"] = [row["wall"] - first for row in matched[:16]]
print(json.dumps(report, indent=2, allow_nan=False))
PY
mv -f -- comparison.json.next comparison.json
printf 'audited\n' >run.phase
