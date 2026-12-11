#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
tools=$(realpath -e "$5")
auditor=$(realpath -e "$6")
cd "$root"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -f pair.exit && -s row-smla-plan-pair.json ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

read -r relative launch manifest < <(python3 -B - <<'PY'
import json
r = json.load(open('row-smla-plan-pair.json'))
print(r['candidate'],r['candidate_launch_sha256'],r['candidate_manifest_sha256'])
PY
)
stage=$(realpath -e "$relative")
[[ "$stage" == "$root/"* ]]
[[ $(sha256sum "$stage/launch.sh" | cut -d' ' -f1) == "$launch" ]]
[[ $(sha256sum "$stage/inputs.sha256" | cut -d' ' -f1) == "$manifest" ]]
parent=$(dirname "$stage")
printf 'candidate\n' >pair.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$parent/smoke-reference" "$pool" "$legacy" \
    "$parent/readiness-recipe" '' 65536 >"$stage/pair-controller.log" 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
printf 'audit\n' >pair.phase
python3 -B "$auditor" "$root" "$control" "$tools" >row-smla-comparison.json.next
mv -- row-smla-comparison.json.next row-smla-comparison.json
printf 'complete\n' >pair.phase
