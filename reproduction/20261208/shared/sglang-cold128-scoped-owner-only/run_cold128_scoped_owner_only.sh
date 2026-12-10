#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
donor=$(realpath -e -- "$3")
preceding=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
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

printf 'waiting-for-vllm-cold128-device-diagnostic\n' >trial.phase
pid=$(cat "$preceding/trace.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/trace.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$preceding/trace.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trace.exit") == 0 ]] || exit 77

printf 'preparing-cold128-scoped-verify-only\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B prepare_cold128_scoped_owner_only.py "$control" "$donor" "$candidate" >launch-contrast.json

printf 'running-cold128-scoped-verify-only\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$control/peer-support/recipe" "" 131072 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-131072.json" "$candidate/fixed-answer-131072.json"
accepted=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$candidate/runtime" --profiles 131072 >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
printf 'cold128-scoped-verify-formal-and-quality-verified\n' >trial.phase
