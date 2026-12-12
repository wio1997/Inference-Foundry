#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
prior=$(realpath -e "$2")
reference=$(realpath -e "$3")
selected=$(realpath -e "$4")
pool=$(realpath -e "$5")
legacy=$(realpath -e "$6")
tools=$(realpath -e "$7")
cd "$job"
exec {guard}>queue.lock
flock -n "$guard"
[[ ! -e queue.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-diagnostic\n' >queue.phase
pid=$(cat "$prior/controller.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$prior/run.exit" ]]; do
    [[ $(readlink -f "/proc/$pid/cwd" 2>/dev/null) == "$prior" || -s "$prior/run.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$prior/run.exit") == 0 && -s "$prior/interval-audit.json" ]]
python3 -B - "$prior/interval-audit.json" <<'PY'
import json
from pathlib import Path
import sys

result = json.loads(Path(sys.argv[1]).read_bytes())
assert result["captured_sha256"] == "79ac531625c5635b8d6ab4a016f1fd6fead0f983eeaa4964842501580accc9b5"
assert result["local_worker_calls_by_mode"]["TARGET_VERIFY"] == 17
PY
prior_arm=$(realpath -e -- "$(cat "$prior/candidate.path")")
[[ "$prior_arm" == "$prior/candidate."* ]]
! docker inspect "$(cat "$prior_arm/name")" >/dev/null 2>&1 || exit 73
printf 'running-subcalls\n' >queue.phase
bash run_c256_scheduler_interval_trial.sh "$job" "$reference" "$selected" "$pool" "$legacy" "$tools" --subcalls
printf 'audited\n' >queue.phase
