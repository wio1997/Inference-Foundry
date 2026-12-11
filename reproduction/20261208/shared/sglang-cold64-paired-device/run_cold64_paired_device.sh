#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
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
printf 'staging-paired-device\n' >diagnostic.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_cold64_paired_device.py "$control" "$candidate" "$6" "$7" "$8" >launch-contrast.json

python3 -B arm_paired_extend.py "$candidate" "$job/diagnostic.exit" >arm.log 2>&1 &
arm_pid=$!
printf '%s\n' "$arm_pid" >arm.pid
printf 'running-paired-device\n' >diagnostic.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >aisbench-and-service.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
if [[ ! -s "$candidate/runtime/paired-device/arm.json" ]]; then
    exit 78
fi
wait "$arm_pid"
printf 'validated-paired-device-load\n' >diagnostic.phase
