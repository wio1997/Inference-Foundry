#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
trial=$(realpath -- "$3")
shift 3
[[ "$stage" == "$root/pr3011-cold-tier."* && "$trial" == "$root/pr3011-cold-tier."* ]]
cd "$stage"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
pid=$(cat "$trial/queue.pid")
deadline=$((SECONDS + 10800))
printf 'waiting-decode-opportunity-trial\n' >queue.phase
until [[ -s "$trial/queue.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$trial/queue.exit") == 0 ]]
run=$(realpath -- "$(cat "$trial/run.path")")
[[ "$run" == "$root/xllm-a3-pr3011-run."* && $(cat "$run/exclusive-decode-opportunity.txt") == 1 ]]
[[ $(sha256sum xllm | cut -d ' ' -f 1) == "$(cat "$run/scheduler-engine.sha256")" ]]
cmp -- "$trial/deepseek_v41.py" deepseek_v41.py
python3 -B - "$run" <<'PY' >trial-receipts.json
from hashlib import sha256
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
formal = run / "aisbench/formal_262144_validated.json"
quality = run / "fixed-answer-262144.json"
d, q = (json.loads(p.read_bytes()) for p in (formal, quality))
assert d["steady_activity_passed"] and d["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
assert (d["request"]["successful"], d["request"]["output_tokens"]) == (32, 1024)
assert (len(q["cases"]), len(q["short_controls"])) == (16, 2)
assert all(row["exact_rendered_answer"] for group in ("cases", "short_controls") for row in q[group])
print(json.dumps({f.name: sha256(f.read_bytes()).hexdigest() for f in (formal, quality)}, indent=2))
PY
printf 'starting-same-engine-flag-off\n' >queue.phase
bash run_pr3011_decode_opportunity_tier.sh "$root" "$stage" "$@" 262144 0 >control.log 2>&1
