#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
pair=$(realpath -e "$2")
reference=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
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
qualified=$(realpath -e "$(cat "$pair/two-wave.path")")
stage=$(mktemp -d "$job/tokenizer.XXXXXX")
printf '%s\n' "$stage" >candidate.path
printf 'staging-tokenizer\n' >run.phase
python3 -B stage_c256_two_wave_tokenizer.py "$reference" "$qualified" "$stage" >binding.json
printf 'waiting-for-primary-pair\n' >run.phase
pair_pid=$(cat "$pair/controller.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$pair/pair.exit" ]]; do
    kill -0 "$pair_pid" 2>/dev/null || [[ -s "$pair/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 15
done
[[ $(cat "$pair/pair.exit") == 0 && -s "$pair/paired.json" ]]
control=$(realpath -e "$(cat "$pair/control.path")")
[[ $(cat "$control/formal.exit") == 0 ]]
if docker inspect "$(cat "$control/name")" >/dev/null 2>&1; then
    printf 'prior-control-container-still-present\n' >run.phase
    exit 73
fi
printf 'running-tokenizer\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 262144 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$qualified/fixed-answer-262144.json" "$stage/fixed-answer-262144.json"
printf 'formal-and-fixed-answers-passed\n' >run.phase
