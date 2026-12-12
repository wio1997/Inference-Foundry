#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$1
stage=$2
cann=/usr/local/Ascend/cann-9.2.0
set +u
source "$cann/set_env.sh"
set -u
tools="$job/profile-tools"
root="$stage/runtime/c256-first-prefill"
export_capture() {
    local cohort=$1 capture=$2 output=$3 readback=native view
    local -a raw views
    mkdir -p "$output"
    mapfile -t raw < <(find "$capture/TP4" -maxdepth 2 -type d -name '*_ascend_pt')
    (("${#raw[@]}" == 1))
    if ! nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "${raw[0]}" \
        --work "$output/native" >"$output/native.log" 2>&1; then
        readback=python
        nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "${raw[0]}" \
            --work "$output/python" --cann-root "$cann" >"$output/python.log" 2>&1
    fi
    mapfile -t views < <(find "$output/$readback" -type f -name trace_view.json)
    (("${#views[@]}" == 1))
    view=${views[0]}
    nice -n 15 python3 -B "$tools/audit_c256_first_prefill_device.py" "$stage" "$view" \
        "${view%/*}/kernel_details.csv" "$tools/audit_cann93_cold32_stream_tail.py" "$output/mapped.json" \
        --cohort "$cohort" >"$output/qualified.json.next"
    mv -f -- "$output/qualified.json.next" "$output/qualified.json"
}

if [[ -d "$root/pure" ]]; then
    export_capture pure "$root/pure" "$job/device-analysis/pure"
    export_capture mixed "$root/mixed" "$job/device-analysis/mixed"
else
    export_capture single "$root" "$job/device-analysis"
fi
