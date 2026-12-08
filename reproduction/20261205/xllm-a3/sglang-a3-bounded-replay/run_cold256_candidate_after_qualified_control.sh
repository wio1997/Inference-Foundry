#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
control=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
cd -- "$stage"
exec {guard}>retry.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >retry.exit.next
    mv -f -- retry.exit.next retry.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet retry-inputs.sha256
[[ $(cat "$control/formal.exit") == 0 && ! -e "$control/compile-seed.json" ]]
[[ ! -e formal.pid && ! -e compile-seed.json ]]
python3 -B - "$control" "$stage" <<'PY'
import hashlib
import json
from pathlib import Path
import shlex
import sys

old, new = (Path(value) for value in sys.argv[1:])
audit = json.loads((old / "independent-cold256.json").read_bytes())
scores = audit["formal_metrics"]
assert len(scores) == 1 and scores[0]["input_tokens"] == 262144 and scores[0]["requests"] == 32
assert len(audit["phases"]) == 2 and all(not p["steady_activity"]["observed_activity"] for p in audit["phases"])
quality = json.loads((old / "fixed-answer-262144.json").read_bytes())
assert len(quality["cases"]) == 16 and len(quality["short_controls"]) == 2
assert all(v["exact_rendered_answer"] for group in ("cases", "short_controls") for v in quality[group])
contrast = json.loads((new / "interval-contrast.json").read_bytes())
assert (contrast["option"], contrast["control"], contrast["candidate"]) == ("--prefill-decode-interval", 1, 2)
for root, key in ((old, "control_measured_launch_sha256"), (new, "candidate_launch_sha256")):
    assert hashlib.sha256((root / "launch.sh").read_bytes()).hexdigest() == contrast[key]
before, after = (shlex.split(shlex.split((root / "launch.sh").read_text())[-1]) for root in (old, new))
idx = before.index(contrast["option"])
assert before[idx + 1] == "1" and after[idx + 1] == "2"
before[idx + 1] = "2"
assert before == after
PY

printf 'running-clean-cold256-interval-2\n' >retry.phase
bash run_sglang_a3_tail_formal.sh "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" '' 262144 >formal-controller.log 2>&1 &
runner=$!
printf '%s\n' "$runner" >formal.pid
wait "$runner"
[[ $(cat formal.exit) == 0 && -s fixed-answer-262144.json ]]
report=$(find runtime/results/sglang -type f -name accepted_phases.json -printf '%h\n' -quit)
python3 -B export_sglang_receipt.py "$report" --reference-tools runtime --profiles 262144 >independent-cold256.json.next
mv -f -- independent-cold256.json.next independent-cold256.json
printf 'candidate-independent-and-quality-verified\n' >retry.phase
