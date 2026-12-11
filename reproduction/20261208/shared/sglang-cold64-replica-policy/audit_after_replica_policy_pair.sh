#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
tools=$(realpath -e "$2")
cd "$job"
exec {guard}>audit.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >audit.exit.next
    mv -- audit.exit.next audit.exit
}
trap finish EXIT
pid=$(cat pair.pid)
deadline=$((SECONDS + 7200))
until [[ -s pair.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s pair.exit ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat pair.exit) == 0 ]]
python3 -B audit_replica_policy_pair.py "$job" "$tools" >paired.json.next
mv -- paired.json.next paired.json
