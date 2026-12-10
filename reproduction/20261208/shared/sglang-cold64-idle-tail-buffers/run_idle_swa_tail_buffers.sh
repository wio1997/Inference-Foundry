#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
preceding=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'staging-cold64-idle-tail-buffers\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
nice -n 15 python3 -B stage_idle_swa_tail_buffers.py "$reference" "$candidate" source render-proof.json \
    cpu-proof.json >launch-contrast.json.next
mv -f -- launch-contrast.json.next launch-contrast.json
printf 'waiting-for-cold128-tail-context\n' >trial.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/trial.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]] || exit 77
printf 'running-cold64-idle-tail-buffers\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
accepted=$(find "$candidate/runtime/results/sglang" -maxdepth 2 -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" --reference-tools "$candidate/runtime" \
    --profiles 65536 >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B audit_idle_swa_tail_buffers.py "$reference" "$candidate" qualified-sqlite.json \
    >idle-tail-qualified.json.next
mv -f -- idle-tail-qualified.json.next idle-tail-qualified.json
printf 'cold64-idle-tail-buffers-verified\n' >trial.phase
