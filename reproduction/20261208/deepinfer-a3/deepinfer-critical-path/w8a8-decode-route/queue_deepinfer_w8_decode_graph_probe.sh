#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
previous=$(realpath -e -- "$2")
prefill_fixture=$(realpath -e -- "$3")
settled_trial=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd "$job"
exec {guard}>decode-probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

python3 -B stage_deepinfer_decode_graph_probe.py "$prefill_fixture" "$job"
bash -n run_deepinfer_w8_decode_graph_probe.sh
printf '%s\n' waiting-cold128-device-release >queue.phase
pid=$(cat "$previous/pacing.pid")
deadline=$((SECONDS + 7200))
until [[ -s "$previous/pacing.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$previous/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$previous/pacing.exit") == 0 && -s "$previous/candidate-native-cold128.json" ]] || exit 77
run=$(realpath -e -- "$(cat "$previous/arm/active-run.path")")
[[ -z $(docker ps --filter "name=task18-deepinfer285-${run##*.}" --format '{{.Names}}') ]]
root=${run%/deepinfer-pr285/*}
printf '%s\n' starting-decode-graph-device-probe >queue.phase
bash run_deepinfer_w8_decode_graph_probe.sh "$job" "$root" "$pool" "$legacy" "$settled_trial" 16 prefill
