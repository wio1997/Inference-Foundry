#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
cd "$job"
exec {guard}>export.lock
flock -n "$guard"
[[ ! -e export.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >export.exit.next
    mv -- export.exit.next export.exit
}
trap finish EXIT
trap 'exit 143' TERM

pid=$(cat diagnostic.pid)
deadline=$((SECONDS + 5400))
until [[ -s diagnostic.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s diagnostic.exit ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 15
done
[[ $(cat diagnostic.exit) == 0 ]]
stage=$(realpath -e "$(cat candidate.path)")
[[ "$stage" == "$job/candidate."* ]]
capture=$stage/runtime/early-prefill/prof-active-tp0
mapfile -t raw < <(find "$capture" -maxdepth 2 -type d -name '*_ascend_pt' | sort)
((${#raw[@]} == 1))
printf '%s\n' exporting >export.phase
name="task18-sglang-early-prefill-export-${job##*.}"
timeout --kill-after=30 1800 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory=12g \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_VISIBLE_DEVICES=void \
    -v "$job:$job" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -w "$job" \
    --entrypoint /bin/bash sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
    -c '
        set -euo pipefail
        job=$1
        capture=$2
        cann=/usr/local/Ascend/cann-9.2.0
        set +u
        source "$cann/set_env.sh"
        set -u
        nice -n 15 python3 -B "$job/profile-tools/analyse_ascend_profile.py" "$capture" \
            --work "$job/device-export" --cann-root "$cann"
        PYTHONPATH="$job/profile-tools" python3 -B "$job/audit_early_prefill.py" \
            "$job" "$job/profile-tools" "$job/device-export" >"$job/early-prefill-audit.json.next"
        mv -- "$job/early-prefill-audit.json.next" "$job/early-prefill-audit.json"
    ' export "$job" "${raw[0]}"
printf '%s\n' exported-and-linked >export.phase
