#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
tools=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
printf '%s  %s\n' 4d9b4afcdf0cb3509b12bd36f899144f4f019fa1913b06fbe9d3a4926d514783 "$recipe/check_ready.py" \
    | sha256sum --check --strict --quiet
printf 'staging-admitted-cold128\n' >run.phase
stage=$(mktemp -d "$job/diagnostic.XXXXXX")
printf '%s\n' "$stage" >candidate.path
PYTHONPATH="$tools" python3 -B stage_cold128_fuseep_rank_skew.py \
    "$reference" "$stage" cold128_fuseep_rank_observer.py >diagnostic-launch.json
printf 'running-cold128-fuseep-rank-skew\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 131072 >diagnostic.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-131072.json" "$stage/fixed-answer-131072.json"
shopt -s nullglob
receipts=("$stage/runtime/fuseep-rank-skew"/rank-??.jsonl)
(( ${#receipts[@]} == 16 ))
sha256sum -- "${receipts[@]}" >rank-receipts.sha256
printf 'cold128-rank-skew-captured\n' >run.phase
