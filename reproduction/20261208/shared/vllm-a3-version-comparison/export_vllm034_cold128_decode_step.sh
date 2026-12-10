#!/usr/bin/env bash
set -euo pipefail
job=$1
member=$2
raw=$3
tools="$job/decode-export-tools"
out="$job/decode-analysis"
mkdir -- "$out"
cann=/usr/local/Ascend/cann-9.3.0
set +u
source "$cann/set_env.sh"
set -u
work="$out/native"
if ! nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "$raw" \
    --work "$work" >"$out/export.json" 2>"$out/export-native.log"; then
    work="$out/python"
    nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "$raw" \
        --work "$work" --cann-root "$cann" >"$out/export.json" 2>"$out/export-python.log"
fi
mapfile -t views < <(find "$work" -type f -name trace_view.json)
(( ${#views[@]} == 1 ))
kernels="${views[0]%/*}/kernel_details.csv"
[[ -s "${views[0]}" && -s "$kernels" ]]
nice -n 15 python3 -B "$tools/summarize_vllm034_decode_graphs.py" \
    "$member" "${views[0]}" "$kernels" >"$out/graph-replay.json.next"
mv -f -- "$out/graph-replay.json.next" "$out/graph-replay.json"
