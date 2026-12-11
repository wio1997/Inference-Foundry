#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
comparison=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
phase_args=(--target-verify-aicpu)
marker=TASK18_SCOPED_TARGET_VERIFY_REDUCTION
phase=target-verify-aicpu
if [[ "${7:-}" == --target-verify-fp32 ]]; then
    phase_args=(--target-verify-fp32)
    marker=TASK18_FP32_TARGET_VERIFY_REDUCTION
    phase=target-verify-fp32
elif [[ "${7:-}" == --mtp0-fp32 ]]; then
    phase_args=(--mtp0-fp32-source "$(realpath -e "$8")")
    marker=TASK18_MTP0_FP32_REDUCTION
    phase=mtp0-fp32
elif [[ -n "${7:-}" ]]; then
    phase_args=(--draft-wob-source "$(realpath -e "$7")")
    marker=TASK18_SCOPED_DRAFT_WOB_REDUCTION
    phase=draft-wob-aicpu
fi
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
printf 'staging-%s\n' "$phase" >run.phase
python3 -B "$job/stage_cold64_verify_prefix.py" "$control" "$candidate" \
    --scoped --native-tail "${phase_args[@]}" >launch-contrast.json
printf 'running-%s\n' "$phase" >run.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >diagnostic.log 2>&1 &
child=$!
trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
wait "$child"
trap 'exit 143' TERM
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
python3 -B - "$candidate/runtime/baseline/sglang/server.log" "$marker" <<'PY'
from pathlib import Path
import re
import sys
log = Path(sys.argv[1]).read_bytes()
pattern = sys.argv[2].encode() + rb" rank=(\d+) rows=(\d+)"
records = [(int(rank), int(rows)) for rank, rows in re.findall(pattern, log)]
assert {rank for rank, _ in records} == set(range(16)), records
assert all(rows > 0 for _, rows in records)
if sys.argv[2] == "TASK18_FP32_TARGET_VERIFY_REDUCTION":
    assert all(rows in (5, 10, 15, 20) for _, rows in records), records
elif sys.argv[2] == "TASK18_MTP0_FP32_REDUCTION":
    assert all(rows in (4, 8, 12, 16) for _, rows in records), records
PY
printf '%s-replay-verified\n' "$phase" >run.phase
