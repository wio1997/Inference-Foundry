#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
previous=$(realpath -e "$3")
helpers=$(realpath -e "$4")
pool=$(realpath -e "$5")
legacy=$(realpath -e "$6")
recipe=$(realpath -e "$7")
cd "$job"
export PYTHONPATH="$job:$helpers"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
[[ $(cat "$previous/trial.exit") == 0 ]]
printf '%s  %s\n' \
    9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70 "$recipe/check_ready.py" \
    520072f21a69d7df0764c1762597273189ac649d0203ae4c565d30582b926208 "$recipe/deployment/sglang-docker.json" \
    | sha256sum --check --strict --quiet

printf 'staging-fused-remap\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
control=$(realpath -e -- "$(cat "$previous/control.path")")
printf '%s\n' "$candidate" >candidate.path
printf '%s\n' "$control" >control.path
python3 -B - "$reference" "$candidate" "$control" "$previous" <<'PY' >launch-contrast.json
from pathlib import Path
import json
import sys

from qualify_fuseep_placement_pair import reuse_control
from stage_cold128_eplb_remap import stage
from stage_cold128_fuseep_rank_skew import copy_startup_cache

reference, candidate, control, previous = map(Path, sys.argv[1:])
launch = stage(reference, candidate, Path("reference-dispatch.py"), Path("fuseep_eplb_remap.py"))
control_launch = reuse_control(control, candidate, launch, previous)
launch["reused_bootstrap_compile_files"] = copy_startup_cache(candidate, reference)
print(json.dumps({"candidate": launch, "control": control_launch}, indent=2))
PY
cp -p "$previous/control-qualified-sqlite.json" control-qualified-sqlite.json
printf 'running-remap-cold128\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 131072 >candidate.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-131072.json" "$candidate/fixed-answer-131072.json"
accepted=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" --reference-tools "$candidate/runtime" \
    --profiles 131072 >candidate-qualified-sqlite.json.next
mv -- candidate-qualified-sqlite.json.next candidate-qualified-sqlite.json
python3 -B qualify_fuseep_placement_pair.py compare "$job" >paired-placements.json.next
mv -- paired-placements.json.next paired-placements.json
printf 'cold128-formal-remap-qualified\n' >trial.phase
