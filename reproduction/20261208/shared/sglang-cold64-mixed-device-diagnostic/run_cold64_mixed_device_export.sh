#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
cd "$job"
exec {guard}>device-analysis.lock
flock -n "$guard"
[[ ! -e device-analysis.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >device-analysis.exit.next
    mv -f -- device-analysis.exit.next device-analysis.exit
}
trap finish EXIT
trap 'exit 143' TERM

pid=$(cat run.pid)
printf 'waiting-for-cold64-diagnostic\n' >device-analysis.phase
deadline=$((SECONDS+5400))
until [[ -s run.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s run.exit ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat run.exit) == 0 ]] || exit 77
stage=$(realpath -e -- "$(cat candidate.path)")
[[ "$stage" == "$job/diagnostic."* ]]
sha256sum --check --quiet --strict trace-inputs.sha256
trace="$stage/runtime/request-trace"
[[ -d "$trace" ]]
printf 'exporting-cold64-request-bound-profiles\n' >device-analysis.phase
name="task18-sglang-cold64-prof-export-${job##*.}"
timeout --kill-after=20 1500 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory=12g \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_VISIBLE_DEVICES=void \
    -v "$job:$job" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -w "$job" \
    --entrypoint /bin/bash sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
    "$job/profile-tools/export_cold64_mixed_profiles.sh" "$job" "$trace"
printf 'cold64-device-profile-linked\n' >device-analysis.phase
