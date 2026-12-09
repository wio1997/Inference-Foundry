#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
digest=$3
host=$4
cd -- "$work"
exec {guard}>xllm-replay-comparison.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >xllm-replay-comparison.exit.next
    mv -f -- xllm-replay-comparison.exit.next xllm-replay-comparison.exit
}
trap finish EXIT
trap 'exit 143' TERM

runtime=$(cat xllm-qualified-replay.path)
pid=$(cat qualified-replay-queue.pid)
last=-1
refresh() {
    python3 -B compare-tools/compare_xllm_vllm_on_replay_host.py "$work" "$reference" "$digest" "$host" \
        >xllm-vllm-qualified-comparison.json.next
    mv -f -- xllm-vllm-qualified-comparison.json.next xllm-vllm-qualified-comparison.json
}
while :; do
    count=$(find "$runtime" -maxdepth 1 -type f -name 'replay-qualified-*.json' -printf . | wc -c)
    if (( count != last )); then
        refresh
        last=$count
    fi
    if [[ -s qualified-replay-queue.exit ]]; then
        status=$(cat qualified-replay-queue.exit)
        refresh
        [[ "$status" == 0 ]] || exit 77
        python3 -B -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["qualified_xllm_tiers"] == 4 else 1)' \
            xllm-vllm-qualified-comparison.json
        exit 0
    fi
    kill -0 "$pid" 2>/dev/null || [[ -s qualified-replay-queue.exit ]] || exit 76
    sleep 30
done
