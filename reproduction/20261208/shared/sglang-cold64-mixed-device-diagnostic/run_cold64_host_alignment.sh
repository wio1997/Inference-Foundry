#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
formal_reader=$(realpath -e -- "$3")
cd "$job"
exec {guard}>host-alignment.lock
flock -n "$guard"
[[ ! -e host-alignment.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >host-alignment.exit.next
    mv -f -- host-alignment.exit.next host-alignment.exit
}
trap finish EXIT
trap 'exit 143' TERM

wait_for_file() {
    local exit_file=$1 process=$2 deadline=$((SECONDS+5400))
    until [[ -s "$exit_file" ]]; do
        kill -0 "$process" 2>/dev/null || [[ -s "$exit_file" ]] || return 76
        ((SECONDS < deadline)) || return 75
        sleep 15
    done
}

printf 'waiting-for-cold64-request-records\n' >host-alignment.phase
wait_for_file run.exit "$(cat run.pid)"
[[ $(cat run.exit) == 0 ]]
wait_for_file clock-observer.exit "$(cat clock-observer.pid)"
[[ $(cat clock-observer.exit) == 0 ]]
tools="$job/host-alignment-tools"
verify() {
    nice -n17 python3 -B "$tools/audit_cold64_mixed_host_alignment.py" \
        "$job" "$reference" "$job/clock-proof.json" \
        "$tools/audit_cold32_target_intervals.py" "$tools/audit_spare_following_client_gap.py" \
        "$formal_reader" "$reference/runtime/analyze_stream_timeline.py"
}
printf 'cold64-host-alignment-validating\n' >host-alignment.phase
verify >host-alignment.json.next
mv -f -- host-alignment.json.next host-alignment.json
printf 'cold64-host-alignment-complete\n' >host-alignment.phase
