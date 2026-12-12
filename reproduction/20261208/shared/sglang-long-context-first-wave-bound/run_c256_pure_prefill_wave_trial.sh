#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
metrics_tools=$(realpath -e "$5")
prior_pair=$(realpath -e "$6")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
[[ $(cat "$prior_pair/pair.exit") == 0 ]]
stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
printf 'staging\n' >run.phase
python3 -B stage_c256_pure_prefill_wave_trial.py "$reference" "$stage" native_dp_attn.py >source-binding.json
printf 'running-candidate\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 262144 >candidate.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-262144.json" "$stage/fixed-answer-262144.json"
python3 -B audit_c256_pure_prefill_wave_trial.py "$stage" "$prior_pair" "$metrics_tools" >qualified.json.next
mv -f -- qualified.json.next qualified.json
printf 'audited\n' >run.phase
