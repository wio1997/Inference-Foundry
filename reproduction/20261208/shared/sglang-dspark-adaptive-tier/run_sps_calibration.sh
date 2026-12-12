#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
cd "$job"
exec {guard}>calibration.lock
flock -n "$guard"
[[ ! -e calibration.exit && $(cat "$reference/pair.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >calibration.exit.next
    mv -- calibration.exit.next calibration.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
printf 'staging\n' >calibration.phase
python3 -B stage_sps_calibration.py "$reference/control" "$candidate" native_dspark_sps_profiler.py >source-binding.json
printf 'service-and-profiler\n' >calibration.phase
bash "$candidate/run_sps_calibration.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/readiness-recipe" "" 65536 >service-and-profiler.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
python3 -B audit_sps_calibration.py "$candidate/runtime/sps-calibration" >sps-calibration-audit.json.next
mv -- sps-calibration-audit.json.next sps-calibration-audit.json
printf 'audited\n' >calibration.phase
