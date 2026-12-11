#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
comparison=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
[[ $(cat "$comparison/pair.exit") == 0 ]]

candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
printf 'staging-target-verify-aicpu\n' >run.phase
python3 -B "$job/stage_cold64_verify_prefix.py" "$control" "$candidate" \
    --scoped --native-tail --target-verify-aicpu >launch-contrast.json
printf 'running-target-verify-aicpu\n' >run.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >diagnostic.log 2>&1 &
child=$!
trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
wait "$child"
trap 'exit 143' TERM
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
python3 -B - "$candidate/runtime/baseline/sglang/server.log" <<'PY'
from pathlib import Path
import re
import sys
log = Path(sys.argv[1]).read_bytes()
pattern = rb"TASK18_SCOPED_TARGET_VERIFY_REDUCTION rank=(\d+) rows=(\d+)"
records = [(int(rank), int(rows)) for rank, rows in re.findall(pattern, log)]
assert {rank for rank, _ in records} == set(range(16)), records
assert all(rows > 0 for _, rows in records)
PY
printf 'target-verify-aicpu-replay-verified\n' >run.phase
