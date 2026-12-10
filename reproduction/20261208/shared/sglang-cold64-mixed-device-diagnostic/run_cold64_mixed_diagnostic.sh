#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
stage=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM
printf 'cold64-mixed-diagnostic-running\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 65536 >diagnostic.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-65536.json" "$stage/fixed-answer-65536.json"
shopt -s nullglob
host_traces=("$stage/runtime/request-trace"/scheduler-*.jsonl)
device_profiles=("$stage/runtime/request-trace"/following-device-*.json)
if (("${#host_traces[@]}"==0)); then
    printf 'cold64-mixed-diagnostic-rid-absent\n' >run.phase
    exit 79
fi
sha256sum "${host_traces[@]}" "${device_profiles[@]}" >trace-inputs.sha256
printf 'cold64-mixed-diagnostic-captured\n' >run.phase
