#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
cd "$job"
exec {lease}>audit.lock
flock -n "$lease"
[[ ! -e audit.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >audit.exit.next
    mv -- audit.exit.next audit.exit
}
trap finish EXIT
pid=$(cat run.pid)
deadline=$((SECONDS+5400))
until [[ -s run.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s run.exit ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 15
done
[[ $(cat run.exit) == 0 ]]
sha256sum --check --strict --quiet rank-receipts.sha256
python3 -B audit_cold64_replica_source.py "$job" >replica-source-audit.json.next
mv -- replica-source-audit.json.next replica-source-audit.json
