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

printf 'staging-cold64-single-dp-prefill-bound\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B prepare_cold64_single_dp_prefill_bound.py \
    "$reference/swa-tail-overlay/deepseek_v4.py" "$reference/swa-tail-overlay/fuseep_dsv41.py" \
    "$reference/runtime/continuation_G76_original_binding_model_20261115/hc_row_shard.py" \
    source >source-preflight.json
nice -n 15 python3 -B stage_cold64_single_dp_prefill_bound.py "$reference" "$candidate" source \
    source-preflight.json >launch-contrast.json.next
mv -f -- launch-contrast.json.next launch-contrast.json

printf 'waiting-for-cold256-qli-runtime-budget\n' >trial.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/trial.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]] || exit 77

printf 'running-cold64-single-dp-prefill-bound\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
accepted=$(find "$candidate/runtime/results/sglang" -maxdepth 2 -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" --reference-tools "$candidate/runtime" \
    --profiles 65536 >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B audit_cold64_single_dp_prefill_bound.py "$reference" "$candidate" qualified-sqlite.json \
    >one-dp-qualified.json.next
mv -f -- one-dp-qualified.json.next one-dp-qualified.json
printf 'cold64-single-dp-prefill-bound-verified\n' >trial.phase
