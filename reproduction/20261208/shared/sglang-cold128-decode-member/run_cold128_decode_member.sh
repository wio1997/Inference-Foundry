#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd "$job"
exec {guard}>observation.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >observation.exit.next
    mv -f -- observation.exit.next observation.exit
}
trap finish EXIT
trap 'exit 143' TERM
printf 'preparing-128k-pure-decode-diagnostic\n' >observation.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B prepare_cold128_decode_member.py "$control" "$candidate" "$job" target.json >diagnostic-launch.json

printf 'waiting-for-prior-formal-exit\n' >observation.phase
prior_pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 7200))
until [[ -s "$preceding/trial.exit" ]]; do
    ps -p "$prior_pid" -o pid= | grep -q '[0-9]' || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]] || exit 77
printf 'running-128k-pure-decode-diagnostic\n' >observation.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$control/peer-support/recipe" "" 131072 >diagnostic-controller.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-131072.json" "$candidate/fixed-answer-131072.json"
mapfile -t traces < <(find "$candidate/runtime/request-trace" -maxdepth 1 -type f -name 'scheduler-*.jsonl' | sort)
(( ${#traces[@]} > 0 ))
grep -q '"phase":"profiler.member"' "${traces[@]}" || grep -q '"phase": "profiler.member"' "${traces[@]}"
test -n "$(find "$candidate/runtime/request-trace" -maxdepth 1 -type d -name 'device-mixed-decode-*' -print -quit)"
printf '128k-pure-decode-raw-ready-for-analysis\n' >observation.phase
