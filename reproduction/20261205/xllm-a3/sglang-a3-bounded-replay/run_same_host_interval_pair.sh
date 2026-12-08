#!/usr/bin/env bash
set -euo pipefail
umask 077

pair=$(realpath -- "$1")
control=$(realpath -- "$2")
candidate=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
[[ "$control" == "$pair/"* && "$candidate" == "$pair/"* && "$candidate" != "$control" ]]
cd -- "$pair"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet pair-inputs.sha256
python3 -B - "$control" "$candidate" <<'PY'
import hashlib
import json
from pathlib import Path
import shlex
import sys

control, candidate = (Path(arg) for arg in sys.argv[1:])
record = json.loads((candidate / "interval-contrast.json").read_bytes())
assert (record["option"], record["control"], record["candidate"]) == ("--prefill-decode-interval", 1, 2)
for stage, key in ((control, "control_measured_launch_sha256"), (candidate, "candidate_launch_sha256")):
    assert hashlib.sha256((stage / "launch.sh").read_bytes()).hexdigest() == record[key]
first, second = (shlex.split(shlex.split((stage / "launch.sh").read_text())[-1]) for stage in (control, candidate))
index = first.index(record["option"])
assert first[index + 1] == "1" and second[index + 1] == "2"
first[index + 1] = "2"
assert first == second
PY

run_arm() {
    local stage=$1 previous=$2
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
        "$stage/peer-support/recipe" "$previous" 262144 >"$stage/formal-controller.log" 2>&1 &
    local runner=$!
    printf '%s\n' "$runner" >"$stage/formal.pid"
    wait "$runner"
    [[ $(cat "$stage/formal.exit") == 0 && -s "$stage/fixed-answer-262144.json" ]]
    local report
    report=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
    python3 -B "$pair/export_sglang_receipt.py" "$report" --reference-tools "$stage/runtime" --profiles 262144 \
        >"$stage/independent-cold256.json.next"
    mv -f -- "$stage/independent-cold256.json.next" "$stage/independent-cold256.json"
}

printf 'running-cold256-interval-1\n' >pair.phase
run_arm "$control" ''
printf 'running-cold256-interval-2\n' >pair.phase
run_arm "$candidate" "$control"
printf 'both-cold256-arms-independently-verified\n' >pair.phase
