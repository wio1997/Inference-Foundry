#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
prior=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
metrics_tools=$(realpath -e "$5")
cd "$job"
exec {lease}>pair.lock
flock -n "$lease"
[[ ! -e pair.exit && $(cat "$prior/pair.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
for arm in two-wave control; do
    stage=$(mktemp -d "$job/$arm.XXXXXX")
    printf '%s\n' "$stage" >"$arm.path"
    printf 'staging-%s\n' "$arm" >pair.phase
    python3 -B stage_c64_prefill_two_waves.py "$prior/control" "$stage" "$arm" >"$arm-binding.json"
done
python3 -B - <<'PY' >pair-scope.json
import json
from pathlib import Path
from audit_c256_two_waves_pair import scope
from stage_c64_prefill_two_waves import C64_WRAPPER_SHA

paths = [Path(Path(f"{name}.path").read_text().strip()) for name in ("control", "two-wave")]
print(json.dumps(scope(*paths, C64_WRAPPER_SHA), indent=2))
PY
for arm in two-wave control; do
    stage=$(cat "$arm.path")
    printf 'running-%s\n' "$arm" >pair.phase
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$prior/smoke-reference" \
        "$pool" "$legacy" "$prior/readiness-recipe" "" 65536 >"$arm.log" 2>&1
    [[ $(cat "$stage/formal.exit") == 0 ]]
    cmp -- "$prior/control/fixed-answer-65536.json" "$stage/fixed-answer-65536.json"
done
python3 -B - "$job" "$metrics_tools" <<'PY' >paired.json.next
import json
from pathlib import Path
import sys
from audit_c256_two_waves_pair import audit
from stage_c64_prefill_two_waves import C64_WRAPPER_SHA

print(json.dumps(audit(*(Path(value) for value in sys.argv[1:]), 65536, C64_WRAPPER_SHA), indent=2, allow_nan=False))
PY
mv -- paired.json.next paired.json
printf 'audited\n' >pair.phase
