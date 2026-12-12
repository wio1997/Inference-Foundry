#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
selected=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
tools=$(realpath -e "$6")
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
arm=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$arm" >candidate.path
printf 'staging\n' >run.phase
python3 -B stage_c256_slot_seq_readback.py "$reference/control" "$selected" "$arm" overlap_utils.native.py \
    --input-tokens 65536 >source-binding.json
printf 'running-slot-copy\n' >run.phase
bash "$arm/run_sglang_a3_tail_formal.sh" "$arm" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/readiness-recipe" "" 65536 >candidate.log 2>&1
cmp -- "$selected/fixed-answer-65536.json" "$arm/fixed-answer-65536.json"
python3 -B audit_c256_npu_seq_readback.py "$selected" "$arm" "$tools" \
    --candidate-label slot_copy --input-tokens 65536 >comparison.json.next
mv -f -- comparison.json.next comparison.json
printf 'audited\n' >run.phase
