#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
parent=$(realpath -- "$3")
builder_host=$4
builder_directory=$5
shift 5
[[ "$stage" == "$root/pr3011-cold-tier."* && "$parent" == "$root/pr3011-cold-tier."* ]]
[[ "$builder_host" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ && "$builder_directory" =~ ^/[a-zA-Z0-9/_.-]+$ ]]
cd "$stage"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
pid=$(cat "$parent/tier.pid")
deadline=$((SECONDS + 14400))
printf 'waiting-parent-cold256\n' >queue.phase
until [[ -s "$parent/tier.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
if [[ $(cat "$parent/tier.exit") == 0 ]]; then
    run=$(realpath -- "$(cat "$parent/run.path")")
    [[ "$run" == "$root/xllm-a3-pr3011-run."* ]]
    if python3 -B - "$run" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
formal = run / "aisbench/formal_262144_validated.json"
quality = run / "fixed-answer-262144.json"
if not (formal.is_file() and quality.is_file()):
    raise SystemExit(1)
r, q = (json.loads(p.read_bytes()) for p in (formal, quality))
complete = (r["steady_activity_passed"] and r["request"]["successful"] == 32
            and r["request"]["output_tokens_per_s"] > 72.8107
            and len(q["cases"]) == 16 and all(x["exact_rendered_answer"] for x in q["cases"]))
raise SystemExit(0 if complete else 1)
PY
    then
        printf 'parent-met-same-host-reference\n' >queue.phase
        exit 0
    fi
fi

printf 'receiving-scheduler-executable\n' >queue.phase
ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 "$builder_host" \
    "test \"\$(cat '$builder_directory/build.exit')\" = 0 && tar -C '$builder_directory' -I 'gzip -1' -cf - xllm engine-build.json" |
    tar --no-same-owner -xzf -
[[ $(sha256sum engine-build.json | cut -d ' ' -f 1) == $(cat engine-build.expected) ]]
sha256sum xllm engine-build.json >>inputs.sha256
printf 'starting-cold256-with-decode-opportunity\n' >queue.phase
bash run_pr3011_decode_opportunity_tier.sh "$root" "$stage" "$@" 262144 1 >candidate.log 2>&1
