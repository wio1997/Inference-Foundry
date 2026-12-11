#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -e "$1")
files=$(realpath -e "$2")
shift 2
cd "$root"
exec {guard}>grid.lock
flock -n "$guard"
[[ ! -e grid.exit ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >grid.exit.next
    mv -- grid.exit.next grid.exit
}
trap finish EXIT
trap 'exit 143' TERM

endpoints=(32768 65536)
if [[ -n ${TASK18_WQB_PROBE_MODEL:-} ]]; then
    endpoints=(65536)
fi
for endpoint in "${endpoints[@]}"; do
    for ratio in 1 2; do
        case_job=$(mktemp -d "$root/prefix-${endpoint}-ratio-${ratio}.XXXXXX")
        cp -- "$files/"*.py "$files/"*.sh "$files/SHA256SUMS" "$case_job/"
        printf '%s\t%s\t%s\n' "$endpoint" "$ratio" "$case_job" >>cases.tsv
        arguments=(--endpoints "$endpoint" --ratios "$ratio")
        if [[ -n ${TASK18_WQB_PROBE_MODEL:-} ]]; then
            arguments=(--endpoint "$endpoint" --ratio "$ratio")
        fi
        if bash "$case_job/run_sparse_prefill_pipeline_probe.sh" "$case_job" "$@" \
                "${arguments[@]}" >"$case_job/controller.log" 2>&1; then
            printf '%s\t%s\t0\n' "$endpoint" "$ratio" >>results.tsv
        else
            printf '%s\t%s\t%s\n' "$endpoint" "$ratio" "$?" >>results.tsv
        fi
    done
done
