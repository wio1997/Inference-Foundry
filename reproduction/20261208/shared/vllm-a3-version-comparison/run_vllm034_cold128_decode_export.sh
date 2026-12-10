#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
cd "$job"
exec {guard}>decode-export.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >decode-export.exit.next
    mv -f -- decode-export.exit.next decode-export.exit
}
trap finish EXIT
trap 'exit 143' TERM
printf 'waiting-for-vllm128-device-capture\n' >decode-export.phase
pid=$(cat trace.pid)
deadline=$((SECONDS + 14400))
until [[ -s trace.exit ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s trace.exit ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat trace.exit) == 0 ]]
base="$job/arm/foundry-runs/spec4/runtime/task18-decode-profile"
mapfile -t members < <(find "$base" -mindepth 2 -maxdepth 2 -type f -name member.json | sort)
(( ${#members[@]} == 1 ))
mapfile -t captured < <(find "$(dirname "${members[0]}")" -mindepth 1 -maxdepth 1 -type d -name '*_ascend_pt' | sort)
(( ${#captured[@]} == 1 ))
(cd decode-export-tools && sha256sum --check --strict --quiet SHA256SUMS)
printf 'exporting-vllm-device-graphs-cann93\n' >decode-export.phase
name="task18-vllm034-cold128-export-${job##*.}"
timeout --kill-after=20 1500 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory 12g \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e ASCEND_VISIBLE_DEVICES=void -v "$job:$job" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -w "$job" --entrypoint /bin/bash sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30 \
    "$job/decode-export-tools/export_vllm034_cold128_decode_step.sh" "$job" "${members[0]}" "${captured[0]}"
printf 'vllm-cold128-worker-device-graphs-verified\n' >decode-export.phase
