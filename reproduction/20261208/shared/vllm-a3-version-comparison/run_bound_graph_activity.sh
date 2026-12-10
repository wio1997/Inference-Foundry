#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
sglang=$(realpath -e -- "$2")
vllm=$(realpath -e -- "$3")
cd "$job"
exec {guard}>analysis.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >analysis.exit.next
    mv -f -- analysis.exit.next analysis.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-vllm-device-release\n' >analysis.phase
pid=$(cat "$vllm/trace.pid")
deadline=$((SECONDS + 10800))
until [[ -s "$vllm/trace.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$vllm/trace.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
graph_activity() {
    local prefix=$1
    local graph_root=$2
    local receipt="$graph_root/graph-replay.json"
    local expected
    local table
    local found=()
    expected=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["kernel_table_sha256"])' "$receipt")
    while IFS= read -r -d '' table; do
        if [[ $(sha256sum "$table" | cut -d ' ' -f1) == "$expected" ]]; then
            found+=("$table")
        fi
    done < <(find "$graph_root" -type f -name kernel_details.csv -print0)
    (( ${#found[@]} == 1 ))
    ionice -c3 nice -n19 python3 -B summarize_bound_graph_activity.py "$receipt" "${found[0]}" >"$prefix.json.next"
    mv -f -- "$prefix.json.next" "$prefix.json"
}

printf 'summarizing-sglang-verified-device-intervals\n' >analysis.phase
graph_activity "sglang-128k-graph-activity" "$sglang/decode-analysis"
[[ $(cat "$vllm/trace.exit") == 0 ]]
printf 'waiting-for-vllm-device-export\n' >analysis.phase
pid=$(cat "$vllm/decode-export.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$vllm/decode-export.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$vllm/decode-export.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 15
done
[[ $(cat "$vllm/decode-export.exit") == 0 ]]
printf 'summarizing-vllm-verified-device-intervals\n' >analysis.phase
graph_activity "vllm-128k-graph-activity" "$vllm/decode-analysis"
printf 'both-device-activity-receipts-ready\n' >analysis.phase
