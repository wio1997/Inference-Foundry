#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
previous=$(realpath -e "$3")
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
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-cold64-reference-repeat\n' >run.phase
deadline=$((SECONDS + 3600))
until [[ -s "$previous/trial.exit" ]]; do
    pid=$(cat "$previous/trial.pid")
    ps -p "$pid" -o args= | grep -Fq "$previous/" || [[ -s "$previous/trial.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$previous/trial.exit") == 0 ]]
stage=$(realpath -e -- "$(cat candidate.path)")
[[ $stage == "$job/diagnostic."* ]]
printf 'running-cold128-first-wave-device-diagnostic\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 131072 >diagnostic.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-131072.json" "$stage/fixed-answer-131072.json"
shopt -s nullglob
traces=("$stage/runtime/request-trace"/scheduler-*.jsonl)
profiles=("$stage/runtime/request-trace"/following-device-prefill-*.json)
(( ${#traces[@]} == 4 && ${#profiles[@]} == 1 ))
sha256sum -- "${traces[@]}" "${profiles[@]}" >trace-inputs.sha256
printf 'cold128-first-wave-device-diagnostic-captured\n' >run.phase
