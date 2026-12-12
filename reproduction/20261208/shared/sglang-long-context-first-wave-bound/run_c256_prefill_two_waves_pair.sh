#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
metrics_tools=$(realpath -e "$5")
device_proof=$(realpath -e "$6")
input_tokens=${7:-262144}
[[ $input_tokens == 131072 || $input_tokens == 262144 ]]
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e pair.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
python3 -B - "$device_proof" <<'PY'
import json
from pathlib import Path
import sys

proof = json.loads(Path(sys.argv[1]).read_bytes())
arm = proof["arms"]["two_waves"]
assert arm["counts_exact"] and arm["max_absolute_error"] == 0
assert arm["paired_median_wall_delta_ms"] < 0
PY

for mode in two-wave control; do
    stage=$(mktemp -d "$job/$mode.XXXXXX")
    printf '%s\n' "$stage" >"$mode.path"
    printf 'staging-%s\n' "$mode" >pair.phase
    python3 -B stage_c256_prefill_two_waves.py "$reference" "$stage" "$mode" >"$mode-binding.json"
    python3 -B - "$mode-binding.json" "$input_tokens" <<'PY'
import json
from pathlib import Path
import sys

binding = json.loads(Path(sys.argv[1]).read_bytes())
assert binding.get("input_tokens", 262144) == int(sys.argv[2])
PY
    printf 'running-%s\n' "$mode" >pair.phase
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
        "$pool" "$legacy" "$reference/peer-support/recipe" "" "$input_tokens" >"$mode.log" 2>&1
    [[ $(cat "$stage/formal.exit") == 0 ]]
    cmp -- "$reference/fixed-answer-$input_tokens.json" "$stage/fixed-answer-$input_tokens.json"
done

python3 -B audit_c256_two_waves_pair.py "$job" "$metrics_tools" --input-tokens "$input_tokens" >paired.json.next
mv -f -- paired.json.next paired.json
printf 'audited\n' >pair.phase
