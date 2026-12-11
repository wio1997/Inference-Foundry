#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
cd "$job"
exec {guard}>device-export.lock
flock -n "$guard"
[[ ! -e device-export.exit ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >device-export.exit.next
    mv -- device-export.exit.next device-export.exit
}
trap finish EXIT
trap 'exit 143' TERM

pid=$(cat diagnostic.pid)
deadline=$((SECONDS+5400))
while [[ ! -s diagnostic.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s diagnostic.exit ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 15
done
[[ $(cat diagnostic.exit) == 0 ]]
stage=$(realpath -e "$(cat candidate.path)")
[[ "$stage" == "$job/candidate."* ]]
tools="$job/profile-tools"
name="task18-sglang-cold64-paired-export-${job##*.}"
printf 'exporting-two-device-profiles\n' >device-export.phase
timeout --kill-after=30 1800 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory=12g \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_VISIBLE_DEVICES=void \
    -v "$job:$job" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -w "$job" \
    --entrypoint /bin/bash sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
    -c '
        set -euo pipefail
        job=$1
        stage=$2
        tools=$3
        cann=/usr/local/Ascend/cann-9.2.0
        set +u
        source "$cann/set_env.sh"
        set -u
        python3 -B "$tools/audit_paired_extend_device.py" "$job" "$tools" --select-only \
            >"$job/selected-device-profiles.json"
        for role in active idle; do
            profile=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" \
                "$job/selected-device-profiles.json" "$role")
            [[ "$profile" == "$stage/runtime/paired-device/prof-$role-"* ]]
            mapfile -t raw < <(find "$profile" -maxdepth 2 -type d -name "*_ascend_pt" | sort)
            ((${#raw[@]} == 1))
            out="$job/device-analysis/$role"
            mkdir -p "$out"
            nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "${raw[0]}" \
                --work "$out/offline" --cann-root "$cann" >"$out/export.log" 2>&1
        done
        nice -n 15 python3 -B "$tools/audit_paired_extend_device.py" "$job" "$tools" \
            >"$job/paired-device-audit.json.next"
        mv -- "$job/paired-device-audit.json.next" "$job/paired-device-audit.json"
    ' profile-export "$job" "$stage" "$tools"
printf 'paired-device-profiles-linked\n' >device-export.phase
