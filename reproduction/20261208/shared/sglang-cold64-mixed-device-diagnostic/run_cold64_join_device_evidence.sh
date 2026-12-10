#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
formal_reader=$(realpath -e -- "$3")
cd "$job"
exec {guard}>joined-evidence.lock
flock -n "$guard"
[[ ! -e joined-evidence.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >joined-evidence.exit.next
    mv -f -- joined-evidence.exit.next joined-evidence.exit
}
trap finish EXIT
trap 'exit 143' TERM

wait_for_file() {
    local name=$1 pid=$2 deadline=$((SECONDS+5400))
    until [[ -s "$name" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$name" ]] || return 76
        ((SECONDS < deadline)) || return 75
        sleep 15
    done
    [[ $(cat "$name") == 0 ]]
}
printf 'waiting-for-bound-host-and-device-evidence\n' >joined-evidence.phase
wait_for_file host-alignment.exit "$(cat host-alignment.pid)"
wait_for_file device-analysis.exit "$(cat device-analysis.pid)"
printf 'validating-overlapping-device-intervals\n' >joined-evidence.phase
shopt -s nullglob
mapped=(device-analysis/*/mapped.json)
(("${#mapped[@]}" > 0))
tools="$job/host-alignment-tools"
for mapping in "${mapped[@]}"; do
    out=${mapping%/*}
    mapfile -t views < <(find "$out/python" -type f -name trace_view.json)
    (("${#views[@]}" == 1))
    view=${views[0]}
    PYTHONPATH="$job/profile-tools" nice -n17 python3 -B "$tools/audit_following_device_exclusive.py" \
        "$mapping" "$view" "${view%/*}/kernel_details.csv" >"$out/exclusive-device-coverage.json.next"
    mv -f -- "$out/exclusive-device-coverage.json.next" "$out/exclusive-device-coverage.json"
done
nice -n17 python3 -B "$tools/audit_cold64_mixed_host_alignment.py" \
    "$job" "$reference" "$job/clock-proof.json" \
    "$tools/audit_cold32_target_intervals.py" "$tools/audit_spare_following_client_gap.py" \
    "$formal_reader" "$reference/runtime/analyze_stream_timeline.py" >host-device-alignment.json.next
mv -f -- host-device-alignment.json.next host-device-alignment.json
printf 'cold64-host-and-device-evidence-verified\n' >joined-evidence.phase
