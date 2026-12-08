#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
job=$(realpath -- "$2")
gaps=$(realpath -- "$3")
batches=$(realpath -- "$4")
profile=${5:-262144}
case "$profile" in
    32768|65536|131072|262144) ;;
    *) exit 64 ;;
esac
label="cold$((profile / 1024))"
cd -- "$stage"
exec {guard}>collect.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >collect.exit.next
    mv -f -- collect.exit.next collect.exit
}
trap finish EXIT
trap 'exit 143' TERM

control=$(realpath -- "$(cat "$job/control.path")")
candidate=$(realpath -- "$(cat "$job/candidate.path")")
printf 'waiting-for-rotated-engram-pair\n' >collect.phase
pid=$(cat "$job/queue.pid")
deadline=$((SECONDS + 10800))
until [[ -s "$job/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$job/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$job/pair.exit") == 0 && $(cat "$candidate/formal.exit") == 0 && $(cat "$control/formal.exit") == 0 ]]
printf 'auditing-rotated-engram-pair\n' >collect.phase
cp -- "$control/independent-$label.json" "control-$label-sqlite.json"
sha256sum "control-$label-sqlite.json" >control.sha256
cmp -- "$control/fixed-answer-$profile.json" "$candidate/fixed-answer-$profile.json"

mapfile -t control_results < <(find "$control/runtime/results/sglang" -name accepted_phases.json -printf '%h\n')
mapfile -t candidate_results < <(find "$candidate/runtime/results/sglang" -name accepted_phases.json -printf '%h\n')
[[ ${#control_results[@]} == 1 && ${#candidate_results[@]} == 1 ]]
python3 -B "$gaps" "${control_results[0]}" "${candidate_results[0]}" \
    --reference-tools "$candidate/runtime" --profiles "$profile" --control-label native-rotated-gate \
    --candidate-label fused-rotated-epilogue >"$label-rotated-engram-stream-gaps.json"
python3 -B "$batches" "$control" "$candidate" \
    --input-tokens "$profile" >"$label-rotated-engram-prefill-batches.json"
cp -- "$candidate/independent-$label.json" "candidate-$label-sqlite.json"

marker=V41_A3_FUSED_ROTATED_ENGRAM_EPILOGUE_ACTIVE
for arm in "$control" "$candidate"; do
    stem=${arm##*/}
    cache="$arm/runtime/sglang_ascops53clamp/cache/triton"
    if [[ -d "$cache" ]]; then
        (cd -- "$cache" && find . -type f -name '*rotated_engram_epilogue_kernel*' -print0 | sort -z | xargs -0r sha256sum)
    fi >"$stem-rotated-engram-triton-objects.sha256"
    { grep -F -c -- "$marker" "$arm/docker.log" || [[ $? == 1 ]]; } >"$stem-epilogue-markers.count"
done
control_stem=${control##*/}
candidate_stem=${candidate##*/}
[[ $(cat "$control_stem-epilogue-markers.count") == 0 ]]
[[ $(cat "$candidate_stem-epilogue-markers.count") -gt 0 ]]
sha256sum -- *.json control.sha256 *-objects.sha256 *.count >pair-evidence.sha256
printf 'rotated-engram-pair-audit-complete\n' >collect.phase
