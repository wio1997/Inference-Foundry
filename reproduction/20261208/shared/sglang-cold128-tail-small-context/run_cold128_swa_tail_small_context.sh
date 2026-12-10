#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
preceding=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'staging-cold128-tail-context\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
nice -n 15 python3 -B stage_cold128_swa_tail_small_context.py "$reference" "$candidate" \
    >launch-contrast.json.next
mv -f -- launch-contrast.json.next launch-contrast.json
python3 -B - "$reference/smoke-reference/launch-review.json" "$candidate" <<'PY'
import hashlib,json,sys
from pathlib import Path
smoke=Path(sys.argv[1])
stage=Path(sys.argv[2])
a,b=(json.loads(p.read_bytes()) for p in (smoke,stage/"launch-review.json"))
assert a["base_launch_sha256"] == b["baseline_launch_sha256"]
assert all(hashlib.sha256((stage/"overlay"/name).read_bytes()).hexdigest()==pin
           for name,pin in a["overlay_sha256"].items())
PY

printf 'waiting-for-cold64-verify-diagnostic\n' >trial.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/trial.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]] || exit 77
printf 'running-cold128-tail-small-context\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 131072 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-131072.json" "$candidate/fixed-answer-131072.json"
accepted=$(find "$candidate/runtime/results/sglang" -maxdepth 2 -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" --reference-tools "$candidate/runtime" \
    --profiles 131072 >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B qualify_cold128_swa_tail_small_context.py "$reference" "$candidate" qualified-sqlite.json \
    >cold128-tail-pair.json.next
mv -f -- cold128-tail-pair.json.next cold128-tail-pair.json
printf 'cold128-tail-small-context-verified\n' >trial.phase
