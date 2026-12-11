#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -e "$1")
pool=$(realpath -e "$2")
legacy=$(realpath -e "$3")
audit=$(realpath -e "$4")
cd "$root"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -f pair.exit && -s engram-cold256-pair.json ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

for role in candidate control; do
    read -r relative launch manifest < <(python3 -B - "$role" <<'PY'
import json
import sys

pair = json.load(open("engram-cold256-pair.json"))
arm = pair["arms"][sys.argv[1]]
print(arm["directory"], arm["launch_sha256"], arm["manifest_sha256"])
PY
    )
    stage=$(realpath -e "$relative")
    [[ "$stage" == "$root/"* ]]
    [[ $(sha256sum "$stage/launch.sh" | cut -d' ' -f1) == "$launch" ]]
    [[ $(sha256sum "$stage/inputs.sha256" | cut -d' ' -f1) == "$manifest" ]]
    printf '%s\n' "$role" >pair.phase
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
        "$stage/peer-support/recipe" '' 262144 >"$stage/formal-controller.log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" >"$stage/formal.pid"
    wait "$pid"
    [[ $(cat "$stage/formal.exit") == 0 && -s "$stage/fixed-answer-262144.json" ]]
    accepted=("$stage"/runtime/results/sglang/*/accepted_phases.json)
    [[ ${#accepted[@]} == 1 && -s "${accepted[0]}" ]]
    python3 -B "$root/export_sglang_receipt.py" "$(dirname "${accepted[0]}")" \
        --reference-tools "$stage/runtime" --profiles 262144 >"$stage/independent-cold256.json.next"
    mv -- "$stage/independent-cold256.json.next" "$stage/independent-cold256.json"
    python3 -B "$audit" "$root" --check-arm "$role" >"$stage/engram-activation.json"
done
python3 -B "$audit" "$root" >engram-cold256-comparison.json.next
mv -- engram-cold256-comparison.json.next engram-cold256-comparison.json
printf 'complete\n' >pair.phase
