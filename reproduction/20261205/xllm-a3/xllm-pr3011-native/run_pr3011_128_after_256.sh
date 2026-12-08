#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
prerequisite=$(realpath -- "$3")
shift 3
[[ "$stage" == "$root/pr3011-cold-tier."* && "$prerequisite" == "$root/pr3011-cold-tier."* ]]
cd "$stage"
exec {guard}>handoff.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >handoff.exit.next
    mv -- handoff.exit.next handoff.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
pid=$(cat "$prerequisite/tier.pid")
deadline=$((SECONDS + 14400))
printf 'waiting-cold256\n' >handoff.phase
until [[ -s "$prerequisite/tier.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$prerequisite/tier.exit") == 0 ]]
run=$(realpath -- "$(cat "$prerequisite/run.path")")
[[ "$run" == "$root/xllm-a3-pr3011-run."* ]]
python3 -B - "$run" <<'PY' >parent-receipt.json
import hashlib
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
perf = run / "aisbench/formal_262144_validated.json"
quality = run / "fixed-answer-262144.json"
d = json.loads(perf.read_bytes())
q = json.loads(quality.read_bytes())
r = d["request"]
assert d["steady_activity_passed"] and d["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
assert r["exact_actual_inputs_match_shared_dataset"]
assert (r["input_tokens"], r["output_tokens"], r["successful"], r["max_concurrency"]) == (262144, 1024, 32, 16)
assert (len(q["cases"]), len(q["short_controls"])) == (16, 2)
assert all(row["exact_rendered_answer"] for group in ("cases", "short_controls") for row in q[group])
print(json.dumps({item.name: hashlib.sha256(item.read_bytes()).hexdigest() for item in (perf, quality)}, indent=2))
PY
printf 'starting-cold128\n' >handoff.phase
bash run_pr3011_mc2_hc_tier.sh "$root" "$stage" "$@" 131072 >candidate.log 2>&1
