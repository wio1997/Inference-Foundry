#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
cd "$job"
exec {lease}>export.lock
flock -n "$lease"
[[ ! -e export.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >export.exit.next
    mv -- export.exit.next export.exit
}
trap finish EXIT
trap 'exit 143' TERM

pid=$(cat trace.pid)
deadline=$((SECONDS+4200))
until [[ -s trace.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s trace.exit ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 15
done
[[ $(cat trace.exit) == 0 ]]
run=$(realpath -e -- "$(cat run.path)")
root=${run%/deepinfer-pr285/*}
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
test -s "$run/target-profile/capture.json"
mapfile -t raw < <(find "$run/target-profile/raw" -maxdepth 2 -type d -name '*_ascend_pt' | sort)
((${#raw[@]} == 1))
python3 -B "$reference/audit_native_four_tier_receipts.py" "$run" --engine deepinfer \
    --receipt-tools "$reference" --reference-tools "$root/aisbench-tools" --profiles 65536 >sqlite.json.next
mv -- sqlite.json.next sqlite.json
name="task18-deepinfer-target-export-${job##*.}"
printf '%s\n' exporting >export.phase
timeout --kill-after=30 1800 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory=12g \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -v "$job:$job" -v "$run:$run:ro" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -w "$job" \
    --entrypoint /bin/bash sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c \
    -c '
        set -euo pipefail
        job=$1
        run=$2
        raw=$3
        cann=/usr/local/Ascend/cann-9.2.1
        set +u
        source "$cann/set_env.sh"
        set -u
        nice -n 15 python3 -B "$job/analyse_ascend_profile.py" "$raw" --work "$job/device-export" --cann-root "$cann"
        python3 -B "$job/audit_deepinfer_target_profile.py" "$run" "$job/device-export" "$job/sqlite.json" >"$job/target-profile-audit.json.next"
        mv -- "$job/target-profile-audit.json.next" "$job/target-profile-audit.json"
    ' export "$job" "$run" "${raw[0]}"
printf '%s\n' exported-and-linked >export.phase
