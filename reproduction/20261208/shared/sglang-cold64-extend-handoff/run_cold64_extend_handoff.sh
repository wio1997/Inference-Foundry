#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
accepted_hash=$6
launch_hash=$7
inputs_hash=$8
cd "$job"
exec {guard}>diagnostic.lock
flock -n "$guard"
[[ ! -e diagnostic.exit ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >diagnostic.exit.next
    mv -- diagnostic.exit.next diagnostic.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
python3 -B - "$recipe" "$control" <<'PY'
import json
from pathlib import Path
import shlex
import sys

recipe, control = map(Path, sys.argv[1:])
assert (recipe / "check_ready.py").is_file()
expected = json.loads((recipe / "deployment/sglang-docker.json").read_bytes())
image = expected[expected.index("--entrypoint") + 2]
assert image in shlex.split((control / "launch.sh").read_text())
PY
printf 'staging-extend-handoff\n' >diagnostic.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_cold64_extend_handoff.py "$control" "$candidate" \
    "$accepted_hash" "$launch_hash" "$inputs_hash" >launch-contrast.json

printf 'running-extend-handoff\n' >diagnostic.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >aisbench-and-service.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
printf 'validated-extend-handoff\n' >diagnostic.phase
