#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'staging-cold64-shared-scheduler-exchange\n' >trial.phase
sha256sum --check --strict --quiet SHA256SUMS
stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
python3 -B stage_cold64_scheduler_shm.py "$control" "$stage" dp_attn.py libdp_sync_shm.so >launch-contrast.json
printf 'running-cold64-shared-scheduler-exchange\n' >trial.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-65536.json" "$stage/fixed-answer-65536.json"
accepted=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$stage/runtime" --profiles 65536 >qualified-sqlite.json.next
mv -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B - "$stage" "$accepted" <<'PY' >formal-exchange-hits.json.next
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

stage, accepted = map(Path, sys.argv[1:])
detected = defaultdict(list)
receipt = accepted.read_bytes()
clock, = (phase["SQLite_timestamp_contract"] for phase in json.loads(receipt)["phase_checks"]
          if phase["phase"] == "formal" and phase["input_tokens"] == 65536)
first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
for match in re.finditer(rb"TASK18_DP_SYNC_SHM rank=(\d+) calls=(\d+) wall_ns=(\d+)", log):
    rank, count, timestamp = map(int, match.groups())
    if first <= timestamp / 1e9 <= last:
        detected[rank].append(count)
if set(detected) != set(range(16)):
    raise ValueError(f"Missing formal scheduler exchange activity on ranks {sorted(set(range(16)) - set(detected))}")
assert all(series == sorted(set(series)) for series in detected.values())
print(json.dumps({
    "scope": "Markers every 256 successful shared scheduler exchanges per rank",
    "formal_counts_by_rank": dict(sorted(detected.items())),
    "accepted_phases_sha256": sha256(receipt).hexdigest(),
    "fixed_answer_sha256": sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest(),
}, indent=2))
PY
mv -- formal-exchange-hits.json.next formal-exchange-hits.json
printf 'cold64-shared-scheduler-exchange-verified\n' >trial.phase
