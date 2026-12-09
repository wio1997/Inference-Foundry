#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
base=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
preceding=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd -- "$job"
exec {lock}>run.lock
flock -n "$lock"
[[ ! -e run.exit && $(cat prepare.exit) == 0 && $(cat "$reference/formal.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

stage=$(realpath -e -- "$(cat candidate.path)")
[[ "$stage" == "$job/candidate."* && ! -e "$stage/formal.phase" && -s rid-binding.json ]]
(cd -- "$stage" && sha256sum --check --quiet --strict inputs.sha256)

printf 'waiting-for-deepinfer-diagnostic-release\n' >run.phase
pid=$(cat "$preceding/pair.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/pair.exit") =~ ^[0-9]+$ ]] || exit 77

printf 'running-diagnostic-cold32-target-trace\n' >run.phase
bash "$base/run_sglang_a3_tail_formal.sh" "$stage" "$base/smoke-reference" "$pool" "$legacy" \
    "$base/peer-support/recipe" "" 32768 >diagnostic-formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-32768.json" "$stage/fixed-answer-32768.json"

mapfile -t trace_files < <(find "$stage/runtime/request-trace" -maxdepth 1 -name 'scheduler-*.jsonl' -type f | sort)
if ((${#trace_files[@]} == 0)); then
    printf 'diagnostic-completed-without-target-trace\n' >run.phase
    exit 78
fi
sha256sum "${trace_files[@]}" >request-trace.sha256
printf 'cold32-target-trace-collected-pending-cpu-audit\n' >run.phase
