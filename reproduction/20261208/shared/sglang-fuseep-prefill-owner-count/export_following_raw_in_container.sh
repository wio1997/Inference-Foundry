#!/usr/bin/env bash
set -euo pipefail
job=$1
trace=$2
scheduler=$3
cann=$4
set +u
source "$cann/set_env.sh"
set -u
tools="$job/profile-tools"
mkdir -p -- "$job/device-analysis"
valid=0
for mode in prefill idle; do
    status="$trace/following-device-$mode-TP4.json"
    [[ -s "$status" ]] || continue
    mapfile -t raw < <(find "$trace/following-device-$mode-TP4" -maxdepth 2 -type d -name '*_ascend_pt' | sort)
    if (("${#raw[@]}" != 1)); then
        printf 'No unique raw capture for %s\n' "$mode"
        continue
    fi
    out="$job/device-analysis/$mode"
    mkdir -p -- "$out"
    method=native
    if ! nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "${raw[0]}"         --work "$out/native" >"$out/export-native.log" 2>&1; then
        method=python
        nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "${raw[0]}"             --work "$out/python" --cann-root "$cann" >"$out/export-python.log" 2>&1 || continue
    fi
    mapfile -t views < <(find "$out/$method" -type f -name trace_view.json | sort)
    (("${#views[@]}" == 1)) || continue
    view=${views[0]}
    if nice -n 15 python3 -B "$tools/audit_following_prefill_device.py" "$status" "$scheduler" "$view"          "${view%/*}/kernel_details.csv" --device-id 4 >"$out/mapped.json.next" 2>"$out/map.log"; then
        mv -f -- "$out/mapped.json.next" "$out/mapped.json"
        ((valid+=1))
    fi
done
((valid > 0))
