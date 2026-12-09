#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
staged=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
previous=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$staged/queue.exit") == 77 && $(cat "$previous/pair.exit") == 1 ]]
grep -Fq 'RuntimeError: Phases with compilation excluded from steady-state scoring: formal_32768' "$previous/arm-1.log"
previous_stage=$(realpath -e -- "$(cat "$previous/arm-1-stage.path")")
previous_run=$(realpath -e -- "$(cat "$previous_stage/run.path")")
previous_name=task18-xllm-${previous_run##*/}
if docker inspect "$previous_name" >/dev/null 2>&1; then
    exit 73
fi
python3 -B - "$previous_run/aisbench" <<'PY'
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
receipt = json.loads((root / "formal_32768_validated.json").read_text())
if receipt["request"]["successful"] != 32 or not receipt["changed_compile_artifacts"]:
    raise ValueError("The last window was not a complete compile-affected window")
if receipt["steady_activity_passed"]:
    raise ValueError("Unexpected steady-state result")
owners = [json.loads(row) for row in (root / "ownership.jsonl").read_text().splitlines()]
if not owners or any(row["foreign_processes"] or row["task_pids"] != 16 for row in owners):
    raise ValueError("Ownership does not support the confirmed handoff")
PY

candidate=$(realpath -e -- "$(cat "$staged/candidate.path")")
[[ "$candidate" == "$staged"/candidate.* && ! -e "$candidate/formal.pid" && ! -e "$candidate/formal.exit" ]]
printf '%s\n' "$candidate" >candidate.path
sha256sum --check --strict "$staged/candidate-launch.sha256"
(cd -- "$candidate" && sha256sum --check --quiet --strict inputs.sha256)
printf 'running-staged-cold32-dp-coordination-after-compile-exclusion\n' >queue.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$candidate/smoke-reference" "$pool" "$legacy" \
    "$candidate/peer-support/recipe" "" 32768 >formal-controller.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-32768.json" "$candidate/fixed-answer-32768.json"
report=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
python3 -B "$reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" "$report" \
    --reference-tools "$candidate/runtime" --profiles 32768 >primary-cold32-dp-coordination-sqlite.json
printf 'cold32-dp-coordination-formal-and-quality-verified\n' >queue.phase
