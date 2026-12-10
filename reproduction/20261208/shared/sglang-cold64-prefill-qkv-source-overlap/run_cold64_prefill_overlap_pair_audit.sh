#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
reader=$(realpath -e -- "$3")
cd "$job"
exec {guard}>pair-audit.lock
flock -n "$guard"
[[ ! -e pair-audit.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair-audit.exit.next
    mv -f -- pair-audit.exit.next pair-audit.exit
}
trap finish EXIT
trap 'exit 143' TERM
printf 'waiting-for-qualified-cold64-overlap\n' >pair-audit.phase
pid=$(cat trial.pid)
deadline=$((SECONDS+7200))
until [[ -s trial.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s trial.exit ]] || exit 76
    ((SECONDS<deadline)) || exit 75
    sleep 20
done
[[ $(cat trial.exit) == 0 ]] || exit 77
printf 'binding-cold64-pair-to-accepted-sqlite\n' >pair-audit.phase
nice -n17 python3 -B pair-tools/audit_cold64_prefill_overlap_pair.py "$job" "$reference" \
    "$reader" "$reference/runtime/analyze_stream_timeline.py" pair-tools/compare_vllm_image_stream_phases.py >paired-cold64-overlap.json.next
mv -f -- paired-cold64-overlap.json.next paired-cold64-overlap.json
printf 'cold64-overlap-pair-verified\n' >pair-audit.phase
