#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
cd "$job"
exec {guard}>diagnostic.lock
flock -n "$guard"
[[ ! -e diagnostic.exit && $(cat "$reference/pair.exit") == 0 ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >diagnostic.exit.next
    mv -- diagnostic.exit.next diagnostic.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
printf '%s\n' staging >diagnostic.phase
python3 -B "${TASK18_COPY_STAGE_SCRIPT:-stage_copy_milestones.py}" "$reference/control" "$candidate" >source-binding.json

python3 -B - "$candidate/runtime" "$job/diagnostic.exit" >arm.log 2>&1 <<'PY' &
import json
from pathlib import Path
import sys
from time import monotonic, sleep

runtime, terminal = map(Path, sys.argv[1:])
deadline = monotonic() + 3600
while not terminal.exists() and monotonic() < deadline:
    for phase_file in (runtime / "results/sglang").glob("*/phase_boundaries.jsonl"):
        for line in phase_file.read_bytes().split(b"\n")[:-1]:
            row = json.loads(line)
            if (row["input_tokens"], row["phase"], row["stage"]) != (65536, "formal", "before_CLI"):
                continue
            target = runtime / "copy-milestones/arm.json"
            pending = target.with_suffix(".next")
            pending.write_text(json.dumps({"cli_start_ns": round(row["wall_epoch_seconds"] * 1e9)}) + "\n")
            pending.replace(target)
            sys.exit(0)
    sleep(0.25)
raise RuntimeError("Formal phase did not arm the copy-readiness probe")
PY
arm_pid=$!
printf '%s\n' "$arm_pid" >arm.pid
printf '%s\n' running-copy-milestones >diagnostic.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/readiness-recipe" "" 65536 >service-and-bench.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
wait "$arm_pid"
cmp -- "$reference/control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
for rank in 0 4 8 12; do
    test -s "$candidate/runtime/copy-milestones/rank-$rank.jsonl"
done
printf '%s\n' captured-and-fixed-answers-passed >diagnostic.phase
