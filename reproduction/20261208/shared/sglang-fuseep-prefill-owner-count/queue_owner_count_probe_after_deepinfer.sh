#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
preceding=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
legacy=$(realpath -e -- "$4")
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet --strict fixture.sha256
printf 'waiting-for-deepinfer-cold128-formal\n' >queue.phase
pid=$(cat "$preceding/pacing.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/pacing.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/pacing.exit") == 0 ]] || exit 77
printf 'probing-sglang-prefill-owner-counts\n' >queue.phase
bash run_fuseep_owner_counts_probe.sh "$job" "$pool" "$legacy" 0
[[ $(cat probe.exit) == 0 ]]
python3 -B - probe.jsonl <<'PY'
import json
from pathlib import Path
import sys

cases = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip().startswith("{")]
assert len(cases) == 7 and all(case["exact"] and case["communication_excluded"] for case in cases)
assert {(case["rows"], case["distribution"]) for case in cases if case["rows"] == 2048} == {
    (2048, "uniform"), (2048, "skew")
}
with Path("owner-count-device-summary.json").open("x") as target:
    json.dump(cases, target, indent=2)
    target.write("\n")
PY
printf 'owner-count-probe-complete\n' >queue.phase
