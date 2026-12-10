#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
support=$(realpath -e -- "$6")
replay_pin=5e9ba42cf0cf8f8be0050f077746a57550c143adb73f0fa4f2c67a7895b18541
cd "$job"
printf '%s  audit_cold128_dynamic_tokenizer.py\n' 723fe0180a780e42ddee9c9a04d2a4fad0bf762360eb01f76ad4ded777cc012a | sha256sum --check --strict --quiet
exec {guard}>trial.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf '%s  route-replay.json\n' "$replay_pin" | sha256sum --check --strict --quiet
printf 'waiting-for-cold256-dynamic-tokenizer\n' >trial.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/trial.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]]
printf 'staging-cold128-refill-capacity\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_cold128_refill_capacity.py "$reference" "$candidate" balanced_refill.py >launch-contrast.json
printf 'running-cold128-refill-capacity\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$support/smoke-reference" \
    "$pool" "$legacy" "$support/peer-support/recipe" "" 131072 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-131072.json" "$candidate/fixed-answer-131072.json"
accepted=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$candidate/runtime" --profiles 131072 >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B finalize_cold128_refill_capacity.py "$reference" "$candidate" "$accepted" >paired-refill-capacity.json.next
mv -f -- paired-refill-capacity.json.next paired-refill-capacity.json
printf 'cold128-refill-capacity-formal-verified\n' >trial.phase
