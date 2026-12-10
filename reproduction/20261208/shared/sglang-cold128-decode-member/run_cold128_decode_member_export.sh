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
printf 'waiting-for-128k-observation\n' >decode-export.phase
pid=$(cat observation.pid)
deadline=$((SECONDS + 7200))
until [[ -s observation.exit ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s observation.exit ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat observation.exit) == 0 ]]
stage=$(realpath -e -- "$(cat candidate.path)")
[[ "$stage" == "$job/candidate."* ]]
(cd decode-analysis-tools && sha256sum --check --quiet --strict SHA256SUMS)
printf 'exporting-offline-cann92-and-joining-graphs\n' >decode-export.phase
name="task18-sglang-cold128-graph-export-${job##*.}"
timeout --kill-after=20 1500 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory=12g \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e ASCEND_VISIBLE_DEVICES=void -v "$job:$job" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -w "$job" --entrypoint /bin/bash sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
    "$job/decode-analysis-tools/export_cold128_decode_member.sh" "$job" "$stage/runtime/request-trace"
printf '128k-decode-graph-exported-and-verified\n' >decode-export.phase
