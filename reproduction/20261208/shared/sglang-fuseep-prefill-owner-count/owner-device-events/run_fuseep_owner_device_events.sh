#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
previous=$(realpath -e -- "$2")
pair=$(realpath -e -- "$3")
split_probe=$(realpath -e -- "$4")
coord=$(realpath -e -- "$5")
cd "$job"
exec {guard}>device-diagnostic.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >device-diagnostic.exit.next
    mv -f -- device-diagnostic.exit.next device-diagnostic.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$previous/diagnostic.exit") == 0 && -s "$previous/owner-rank-arrivals.json" ]]
prior_candidate=$(realpath -e -- "$(cat "$previous/candidate.path")")
[[ "$prior_candidate" == "$previous/"* && $(cat "$prior_candidate/formal.exit") == 0 ]]
[[ -z $(docker ps --filter "name=task18-sglang-batch-route-${prior_candidate##*.}" --format '{{.Names}}') ]]
control=$(realpath -e -- "$(cat "$pair/control.path")")
[[ "$control" == "$pair/"* ]]
stage=$(mktemp -d "$job/candidate.XXXXXX")
python3 -B stage_fuseep_owner_device_events.py stage "$control" "$stage"
printf '%s\n' "$stage" >candidate.path
bash run_fuseep_owner_arrivals_diagnostic.sh "$job" "$pair" "$split_probe" "$coord"
[[ $(cat "$job/diagnostic.exit") == 0 ]]
python3 -B stage_fuseep_owner_device_events.py collect "$stage/runtime/fuseep-owner-arrival" owner-device-events.json.next
mv -f -- owner-device-events.json.next owner-device-events.json
