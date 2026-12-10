#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
legacy=$(realpath -e -- "$4")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(sha256sum "$control/launch.sh" | cut -d' ' -f1) == 608f0e7955b283e5c25462b36176a333839ad4d2f2d89e8a1ab520db28be581b ]]
python3 -B prepare_dp2_readiness_retry.py recipe "$control/peer-support/recipe" "$job/dp2-ready-recipe"
stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
printf 'preparing-dp2-engram512\n' >trial.phase
python3 -B stage_sglang_dp2_with_qli.py "$control" "$stage" >topology-launch-review.json
python3 -B prepare_dp2_readiness_retry.py benchmark "$stage" "$job/topology-launch-review.json"
python3 -B prepare_dp2_engram_chunk.py "$stage/launch.sh" \
    "$stage/runtime/compat/runtime/g33/engram_npu_uva.py" "$stage/launch.sh.next" \
    --candidate-rows 512 >engram-launch-review.json
mv -f -- "$stage/launch.sh.next" "$stage/launch.sh"
python3 -B - "$stage" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

stage = Path(sys.argv[1])
launch = stage / "launch.sh"
review = stage / "launch-review.json"
data = json.loads(review.read_bytes())
data["formal_launch_sha256"] = hashlib.sha256(launch.read_bytes()).hexdigest()
review.write_text(json.dumps(data, indent=2) + "\n")
manifest = stage / "inputs.sha256"
entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
for path in (launch, review):
    entries[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
PY
mkdir -p -- "$stage/runtime/baseline/sglang"
bash -n "$stage/launch.sh"
printf 'running-cold32-dp2-engram512\n' >trial.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$control/smoke-reference" \
    "$pool" "$legacy" "$job/dp2-ready-recipe" "" 32768 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
printf 'cold32-dp2-engram512-collected\n' >trial.phase
