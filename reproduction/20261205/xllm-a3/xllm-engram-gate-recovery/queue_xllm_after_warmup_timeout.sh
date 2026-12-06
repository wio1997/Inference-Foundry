#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
previous=$(realpath -- "$2")
previous_run=$(realpath -- "$3")
candidate=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
[[ "$previous" == "$root"/log/v41-acl-candidate.* ]]
[[ "$previous_run" == "$root"/xllm-v41-acl-trial.* ]]
[[ "$candidate" == "$root"/log/v41-acl-candidate.* && "$candidate" != "$previous" ]]
cd -- "$candidate/trial-driver"
exec {guard}>after-warmup-timeout.lock
flock -n "$guard"

finish() {
    local status=$?
    printf '%s\n' "$status" >after-warmup-timeout.exit.next
    mv -f -- after-warmup-timeout.exit.next after-warmup-timeout.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 2400))
until [[ -s "$previous/trial-driver/trial.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    read -r prior_pid <"$previous/trial-driver/after-diagnostic.pid"
    [[ "$prior_pid" =~ ^[0-9]+$ ]] || exit 76
    if ! ps -p "$prior_pid" -o pid= >/dev/null; then
        [[ -s "$previous/trial-driver/trial.exit" ]] || exit 76
        break
    fi
    sleep 30
done

failure="$previous_run/aisbench/warmup_32768_failure.json"
if [[ ! -s "$failure" || $(cat "$previous/trial-driver/trial.exit") == 0 ]]; then
    printf 'not-a-32k-warmup-timeout\n' >trigger.txt
    exit 0
fi
if ! python3 - "$failure" <<'PY'
import json
from pathlib import Path
import sys

record = json.loads(Path(sys.argv[1]).read_text())
expected = {"phase": "warmup", "input_tokens": 32768, "exit_code": 124, "phase_limit_seconds": 1200}
sys.exit(0 if record == expected else 1)
PY
then
    printf 'not-the-1200-second-client-timeout\n' >trigger.txt
    exit 0
fi
if grep -qE 'OutOfMemoryError|Segmentation fault|^F[0-9]{4} .*Check failed' "$previous_run"/rank-*.log; then
    printf 'engine-failure-requires-diagnosis\n' >trigger.txt
    exit 0
fi

printf 'retry-with-longer-client-deadline\n' >trigger.txt
bash ./queue_xllm_after_diagnostic.sh "$root" "$previous" "$candidate" "$model" "$pool" "$legacy" "$previous"
