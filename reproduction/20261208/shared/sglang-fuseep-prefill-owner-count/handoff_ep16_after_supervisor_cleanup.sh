#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
ep=$(realpath -e -- "$2")
handoff=$(realpath -e -- "$3")
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

test ! -e "$ep/queue.exit"
name=$(cat "$ep/container.name")
[[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.State.Running}}' "$name") == "$name true" ]]
[[ $(docker top "$name" -eo pid,comm | awk 'NR>1 { print $2 }') == pt_elastic ]]
[[ $(npu-smi info | grep -c 'No running processes found in NPU') == 8 ]]
(cd -- "$ep" && sha256sum --check --strict --quiet fixture.sha256)
python3 -B complete_ep16_receipt_after_worker_exit.py "$ep" owner-count-ep16-summary.json completed-worker-sha256.json
date -Is >supervisor-cleanup.started
docker stop --time 12 "$name" >supervisor-cleanup.log

WAIT_START=$SECONDS
until [[ -s "$ep/queue.exit" && -s "$handoff/handoff.exit" ]]; do
    ((SECONDS - WAIT_START < 120)) || exit 75
    sleep 5
done
# If the original dispatcher reached its model launch, it owns that work.
[[ $(cat "$ep/queue.exit") != 0 && $(cat "$handoff/handoff.exit") == 77 ]]
if docker inspect "$name" >/dev/null 2>&1; then
    exit 73
fi
cp -p -- "$ep/fuseep_dsv41.py" "$ep/fuseep_owner_counts.py" .
sha256sum fuseep_dsv41.py fuseep_owner_counts.py >fixture.sha256
printf 'ep16-worker-results-qualified-supervisor-cleaned\n' >queue.phase
