#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
ep16=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd -- "$job"
exec {guard}>handoff.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >handoff.exit.next
    mv -f -- handoff.exit.next handoff.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet --strict upload.sha256

printf 'waiting-for-fuseep-owner-ep16\n' >handoff.phase
pid=$(cat "$ep16/queue.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$ep16/queue.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$ep16/queue.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$ep16/queue.exit") == 0 ]] || exit 77

if ! python3 -B - "$ep16/owner-count-ep16-summary.json" <<'PY'
import json
from pathlib import Path
import sys

rows = {r["case"]: r for r in json.loads(Path(sys.argv[1]).read_text())}
for route in ("uniform", "skew"):
    row = rows[route]
    timing = row["timing"]
    if timing["direct"]["median_rank_ms"] >= timing["legacy"]["median_rank_ms"]:
        raise SystemExit(f"No EP16 median latency signal for {route}")
PY
then
    printf 'ep16-did-not-justify-a-formal-cold32-run\n' >handoff.phase
    exit 78
fi
printf 'starting-cold32-after-fuseep-ep16\n' >handoff.phase
bash run_primary_cold32_owner_count.sh "$job" "$reference" "$ep16" "$pool" "$legacy"
printf 'cold32-owner-count-formal-complete\n' >handoff.phase
