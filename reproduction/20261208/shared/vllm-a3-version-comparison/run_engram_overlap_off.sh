#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM
[[ $(cat "$control/comparison.exit") == 0 ]]
python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["eight_raw_request_phases_verified"]' "$control/version-audit.log"
printf 'preparing-cold32-engram-synchronous\n' >trial.phase
python3 -B prepare_engram_overlap_off.py "$control/arm" "$job/arm" "$model" >serving-contrast.json
export TASK18_MAX_IDLE_HBM_MIB=4096
printf 'starting-cold32-engram-synchronous\n' >trial.phase
bash arm/run_spec4_on_reference_host.sh "$job/arm" "$model" "$pool" "$legacy" >formal-controller.log 2>&1
printf 'independently-auditing-engram-stream-pair\n' >trial.phase
python3 -B audit_engram_overlap_pair.py "$control" "$job" >engram-stream-pair.json.next
mv -f -- engram-stream-pair.json.next engram-stream-pair.json
printf 'complete\n' >trial.phase
