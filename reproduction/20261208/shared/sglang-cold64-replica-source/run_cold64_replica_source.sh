#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
prior=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
cd "$job"
exec {lease}>run.lock
flock -n "$lease"
[[ ! -e run.exit && $(cat "$prior/pair.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_cold64_replica_source.py "$prior/control" "$candidate" cold128_fuseep_rank_observer.py >binding.json
printf '%s\n' capturing-cold64-sender-histograms >run.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$prior/smoke-reference" \
    "$pool" "$legacy" "$prior/readiness-recipe" "" 65536 >capture.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$prior/control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
shopt -s nullglob
rows=("$candidate/runtime/fuseep-rank-skew"/rank-??.jsonl)
((${#rows[@]} == 16))
sha256sum -- "${rows[@]}" >rank-receipts.sha256
printf '%s\n' captured-and-fixed-answers-passed >run.phase
