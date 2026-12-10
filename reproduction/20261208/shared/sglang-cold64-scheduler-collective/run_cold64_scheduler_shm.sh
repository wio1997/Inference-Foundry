#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
profile=${6:-65536}
previous=${7:-}
variant=${8:-shared}
case "$profile:$variant" in
    65536:shared) stage_script=(stage_cold64_scheduler_shm.py) ;;
    32768:shared|131072:shared|262144:shared) stage_script=(stage_cold128_scheduler_shm.py --profile "$profile") ;;
    65536:min-one) stage_script=(stage_cold64_prefill_min_one.py) ;;
    *) exit 64 ;;
esac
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

sha256sum --check --strict --quiet SHA256SUMS
if [[ -n "$previous" ]]; then
    previous=$(realpath -e "$previous")
    printf 'waiting-for-preceding-formal-run\n' >trial.phase
    pid=$(cat "$previous/trial.pid")
    deadline=$((SECONDS + 7200))
    until [[ -s "$previous/trial.exit" ]]; do
        ps -p "$pid" -o args= | grep -Fq "$previous/" || [[ -s "$previous/trial.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 20
    done
    [[ $(cat "$previous/trial.exit") == 0 ]]
fi
printf 'staging-cold%s-shared-scheduler-exchange\n' "$((profile / 1024))" >trial.phase
stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
stage_args=("$control" "$stage")
if [[ "$variant" == shared ]]; then
    stage_args+=(dp_attn.py libdp_sync_shm.so)
fi
python3 -B "${stage_script[@]}" "${stage_args[@]}" >launch-contrast.json
printf 'running-cold%s-shared-scheduler-exchange\n' "$((profile / 1024))" >trial.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" "$profile" >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
if [[ "$variant" == min-one ]]; then
    grep -E 'server_args=.+prefill_decode_interval_min_bs[^0-9]*1([, }]|$)' \
        "$stage/runtime/baseline/sglang/server.log" >min-one-config.log
fi
cmp -- "$control/fixed-answer-$profile.json" "$stage/fixed-answer-$profile.json"
accepted=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$stage/runtime" --profiles "$profile" >qualified-sqlite.json.next
mv -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B - "$stage" "$accepted" "$profile" <<'PY' >formal-exchange-hits.json.next
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

stage, accepted = map(Path, sys.argv[1:3])
profile = int(sys.argv[3])
detected = defaultdict(list)
receipt = accepted.read_bytes()
clock, = (phase["SQLite_timestamp_contract"] for phase in json.loads(receipt)["phase_checks"]
          if phase["phase"] == "formal" and phase["input_tokens"] == profile)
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
    "fixed_answer_sha256": sha256((stage / f"fixed-answer-{profile}.json").read_bytes()).hexdigest(),
}, indent=2))
PY
mv -- formal-exchange-hits.json.next formal-exchange-hits.json
printf 'cold%s-shared-scheduler-exchange-verified\n' "$((profile / 1024))" >trial.phase
